{-# LANGUAGE OverloadedStrings #-}

module Trader.NeuralGovernor (
    CandleDecisionContext (..),
    CandleFeedback (..),
    NeuralGovernorConfig (..),
    NeuralGovernorDecision (..),
    NeuralGovernorFeatures (..),
    NeuralGovernorMode (..),
    NeuralGovernorPendingEntry (..),
    NeuralGovernorRolloutMode (..),
    NeuralGovernorState (..),
    candleRewardTargets,
    defaultNeuralGovernorConfig,
    initNeuralGovernorState,
    neuralGovernorDecide,
    neuralGovernorEnsureState,
    neuralGovernorFeatureCount,
    neuralGovernorHoldReason,
    neuralGovernorObserveCandle,
    neuralGovernorObserveTrade,
    neuralGovernorOpenBlockReason,
    neuralGovernorCounterfactualAdvantage,
    neuralGovernorReward,
    neuralGovernorRolloutModeCode,
    neuralGovernorSizingMultiplier,
    neuralGovernorTextFeature,
    parseNeuralGovernorRolloutMode,
) where

import Data.Aeson (
    FromJSON (..),
    ToJSON (..),
    object,
    withObject,
    (.!=),
    (.:),
    (.:?),
    (.=),
 )
import Data.Char (ord, toLower)
import Data.Int (Int64)
import Data.List (foldl', transpose, unzip4)
import Data.Maybe (isJust, isNothing)
import System.Random (mkStdGen, randomRs)

data NeuralGovernorMode
    = NeuralGovernorSizing
    deriving (Eq, Show)

{- | Controls when a trained policy is allowed to affect live orders.
Observe only trains the model, shadow also scores counterfactual decisions,
and enforce applies the policy after the promotion gates pass.
-}
data NeuralGovernorRolloutMode
    = NeuralGovernorObserve
    | NeuralGovernorShadow
    | NeuralGovernorEnforce
    deriving (Eq, Show)

data NeuralGovernorConfig = NeuralGovernorConfig
    { ngcEnabled :: !Bool
    , ngcMode :: !NeuralGovernorMode
    , ngcRolloutMode :: !NeuralGovernorRolloutMode
    , ngcHiddenSize :: !Int
    , ngcLearningRate :: !Double
    , ngcL2 :: !Double
    , ngcGradientClip :: !Double
    , ngcRewardClip :: !Double
    , ngcLossPenaltyScale :: !Double
    , ngcMinTrades :: !Int
    , ngcOpenScoreFloor :: !Double
    , ngcHoldScoreFloor :: !Double
    , ngcMinMultiplier :: !Double
    , ngcMaxMultiplier :: !Double
    , ngcInfluence :: !Double
    , ngcSeed :: !Int
    , ngcPromotionMinTrades :: !Int
    , ngcPromotionMinAdvantage :: !Double
    , ngcRollbackMinTrades :: !Int
    , ngcRollbackAdvantageFloor :: !Double
    }
    deriving (Eq, Show)

data NeuralGovernorFeatures = NeuralGovernorFeatures
    { ngfVolatility :: !(Maybe Double)
    , ngfConfidence :: !(Maybe Double)
    , ngfTrendProbability :: !(Maybe Double)
    , ngfMeanReversionProbability :: !(Maybe Double)
    , ngfHighVolProbability :: !(Maybe Double)
    , ngfDrawdown :: !Double
    , ngfLossStreak :: !Int
    , ngfRollingLoss :: !(Maybe Double)
    , ngfDirection :: !Int
    , ngfBasePositionSize :: !Double
    , ngfMarketGovernorMultiplier :: !Double
    , ngfMarketGovernorBlocked :: !Bool
    , ngfSymbolFeature :: !Double
    , ngfMethodFeature :: !Double
    , ngfIntervalFeature :: !Double
    }
    deriving (Eq, Show)

data NeuralGovernorModel = NeuralGovernorModel
    { ngmInputDim :: !Int
    , ngmHiddenSize :: !Int
    , ngmExamples :: !Int
    , ngmW1 :: [[Double]]
    , ngmB1 :: [Double]
    , ngmW2 :: [Double]
    , ngmB2 :: !Double
    }
    deriving (Eq, Show)

-- Captured when deciding, before the next candle is observed.
data CandleDecisionContext = CandleDecisionContext
    { cdcFeatures :: !NeuralGovernorFeatures
    , cdcStartingPosition :: !Int
    , cdcAllowShort :: !Bool
    , cdcSwitchCost :: !Double
    , cdcFundingPerBar :: !Double
    , cdcFundingBySide :: !Bool
    }
    deriving (Eq, Show)

data CandleFeedback = CandleFeedback
    { cfOpenTime :: !Int64
    , cfFlat :: !Double
    , cfLong :: !Double
    , cfShort :: !(Maybe Double)
    }
    deriving (Eq, Show)

data NeuralGovernorState = NeuralGovernorState
    { ngsModel :: !NeuralGovernorModel
    , ngsLastReward :: !(Maybe Double)
    , ngsEvaluationTrades :: !Int
    , ngsBaselineReturn :: !Double
    , ngsCounterfactualReturn :: !Double
    , ngsPromotedAtEvaluation :: !(Maybe Int)
    , ngsPromotionAdvantage :: !Double
    , ngsCandleCount :: !Int
    , ngsLastCandle :: !(Maybe CandleFeedback)
    , ngsRolledBack :: !Bool
    }
    deriving (Eq, Show)

data NeuralGovernorDecision = NeuralGovernorDecision
    { ngdEnabled :: !Bool
    , ngdMode :: !NeuralGovernorMode
    , ngdRolloutMode :: !NeuralGovernorRolloutMode
    , ngdReady :: !Bool
    , ngdEnforced :: !Bool
    , ngdPromoted :: !Bool
    , ngdRolledBack :: !Bool
    , ngdExamples :: !Int
    , ngdEvaluationTrades :: !Int
    , ngdCounterfactualAdvantage :: !Double
    , ngdScore :: !Double
    , ngdMultiplier :: !Double
    , ngdOpenBlockReason :: !(Maybe String)
    , ngdHoldReason :: !(Maybe String)
    , ngdReason :: !String
    , ngdWarnings :: ![String]
    }
    deriving (Eq, Show)

data NeuralGovernorPendingEntry = NeuralGovernorPendingEntry
    { ngpeFeatures :: !NeuralGovernorFeatures
    , ngpeDecision :: !NeuralGovernorDecision
    }
    deriving (Eq, Show)

defaultNeuralGovernorConfig :: NeuralGovernorConfig
defaultNeuralGovernorConfig =
    NeuralGovernorConfig
        { ngcEnabled = True
        , ngcMode = NeuralGovernorSizing
        , ngcRolloutMode = NeuralGovernorShadow
        , ngcHiddenSize = 12
        , ngcLearningRate = 0.02
        , ngcL2 = 1e-4
        , ngcGradientClip = 5
        , ngcRewardClip = 0.08
        , ngcLossPenaltyScale = 2.5
        , ngcMinTrades = 8
        , ngcOpenScoreFloor = 0
        , ngcHoldScoreFloor = 0.005
        , ngcMinMultiplier = 0.25
        , ngcMaxMultiplier = 1.15
        , ngcInfluence = 5
        , ngcSeed = 1337
        , ngcPromotionMinTrades = 30
        , ngcPromotionMinAdvantage = 0.01
        , ngcRollbackMinTrades = 10
        , ngcRollbackAdvantageFloor = -0.02
        }

initNeuralGovernorState :: NeuralGovernorConfig -> NeuralGovernorState
initNeuralGovernorState cfg0 =
    let cfg = sanitizeConfig cfg0
     in NeuralGovernorState
            { ngsModel = initModel cfg neuralGovernorFeatureCount
            , ngsLastReward = Nothing
            , ngsEvaluationTrades = 0
            , ngsBaselineReturn = 0
            , ngsCounterfactualReturn = 0
            , ngsPromotedAtEvaluation = Nothing
            , ngsPromotionAdvantage = 0
            , ngsCandleCount = 0
            , ngsLastCandle = Nothing
            , ngsRolledBack = False
            }

neuralGovernorEnsureState :: NeuralGovernorConfig -> NeuralGovernorState -> NeuralGovernorState
neuralGovernorEnsureState cfg0 state =
    let cfg = sanitizeConfig cfg0
        model = ngsModel state
     in if ngmInputDim model == neuralGovernorFeatureCount
            && ngmHiddenSize model == ngcHiddenSize cfg
            && modelFinite model
            then state
            else initNeuralGovernorState cfg

neuralGovernorDecide ::
    NeuralGovernorConfig ->
    NeuralGovernorState ->
    NeuralGovernorFeatures ->
    NeuralGovernorDecision
neuralGovernorDecide cfg0 state0 features =
    let cfg = sanitizeConfig cfg0
        state = neuralGovernorEnsureState cfg state0
        model = ngsModel state
        examples = ngmExamples model
        score = clamp (-1) 1 (predictScore model (featureVector features))
        ready = ngcEnabled cfg && examples >= ngcMinTrades cfg
        multiplierRaw = 1 + ngcInfluence cfg * score
        multiplier = clamp (ngcMinMultiplier cfg) (ngcMaxMultiplier cfg) multiplierRaw
        evaluatesPolicy = ngcRolloutMode cfg /= NeuralGovernorObserve
        openBlockReason =
            if ready && evaluatesPolicy && score <= ngcOpenScoreFloor cfg
                then Just neuralGovernorAvoidOpenReason
                else Nothing
        holdReason =
            if ready && evaluatesPolicy && score >= ngcHoldScoreFloor cfg
                then Just neuralGovernorPreferHoldReason
                else Nothing
        promotionEligible = neuralGovernorPromotionEligible cfg state
        promoted = isJust (ngsPromotedAtEvaluation state) || promotionEligible
        enforced =
            ready
                && ngcRolloutMode cfg == NeuralGovernorEnforce
                && promoted
                && not (ngsRolledBack state)
        reason
            | not (ngcEnabled cfg) = "NEURAL_GOVERNOR_DISABLED"
            | ngfMarketGovernorBlocked features = "NEURAL_GOVERNOR_HARD_GATE"
            | not ready = "NEURAL_GOVERNOR_WARMUP"
            | ngsRolledBack state = "NEURAL_GOVERNOR_ROLLED_BACK"
            | ngcRolloutMode cfg == NeuralGovernorObserve = "NEURAL_GOVERNOR_OBSERVE"
            | ngcRolloutMode cfg == NeuralGovernorShadow = "NEURAL_GOVERNOR_SHADOW"
            | not promoted = "NEURAL_GOVERNOR_AWAITING_PROMOTION"
            | otherwise = "NEURAL_GOVERNOR_ENFORCE"
     in if not (ngcEnabled cfg)
            then mkDecision cfg state False False False examples score 1 Nothing Nothing reason []
            else
                if ngfMarketGovernorBlocked features || not ready
                    then mkDecision cfg state False False promoted examples score 1 Nothing Nothing reason []
                    else mkDecision cfg state True enforced promoted examples score multiplier openBlockReason holdReason reason []

-- Rank fixed-size target positions by close-to-close return net of turnover
-- and carry. The midpoint centers the two extremes on opposite sides of zero.
neuralGovernorObserveCandle ::
    NeuralGovernorConfig -> NeuralGovernorState -> CandleDecisionContext -> Int64 -> Double -> Double -> NeuralGovernorState
neuralGovernorObserveCandle cfg0 state0 ctx openTime prevClose close
    | not (ngcEnabled cfg0) = state0
    | maybe False ((>= openTime) . cfOpenTime) (ngsLastCandle state) = state
    | not (all isFiniteDouble [prevClose, close, cost, funding]) || min prevClose close <= 0 || cost < 0 = state
    | null targets = state
    | otherwise =
        let examples =
                [ (featureVector ((cdcFeatures ctx){ngfDirection = direction}), reward)
                | (direction, reward) <- targets
                ]
         in state
                { ngsModel = trainBatch cfg (ngsModel state) examples
                , ngsCandleCount = ngsCandleCount state + 1
                , ngsLastCandle = Just feedback
                }
  where
    cfg = sanitizeConfig cfg0
    state = neuralGovernorEnsureState cfg state0
    cost = cdcSwitchCost ctx
    funding = cdcFundingPerBar ctx
    netReturn direction =
        let turnover = abs (direction - cdcStartingPosition ctx)
            carry = if cdcFundingBySide ctx then direction else abs direction
         in fromIntegral direction * (close / prevClose - 1) - fromIntegral turnover * cost - fromIntegral carry * funding
    shortReturn = if cdcAllowShort ctx then Just (netReturn (-1)) else Nothing
    feedback = CandleFeedback openTime (netReturn 0) (netReturn 1) shortReturn
    targets = candleRewardTargets cfg feedback

-- Work from the exact values of the reported binary64 returns. Rounding the
-- midpoint first can make adjacent outcomes indistinguishable from neutral.
candleRewardTargets :: NeuralGovernorConfig -> CandleFeedback -> [(Int, Double)]
candleRewardTargets cfg0 feedback
    | all (isFiniteDouble . snd) outcomes = map target outcomes
    | otherwise = []
  where
    outcomes = [(0, cfFlat feedback), (1, cfLong feedback)] ++ [(-1, net) | Just net <- [cfShort feedback]]
    cfg = sanitizeConfig cfg0
    returns = map (toRational . snd) outcomes
    midpoint = (maximum returns + minimum returns) / 2
    limit = toRational (ngcRewardClip cfg)
    penalty = toRational (ngcLossPenaltyScale cfg)
    -- Smallest positive subnormal for Double, including gradual underflow.
    smallest = toRational (encodeFloat 1 (fst (floatRange (0 :: Double)) - floatDigits (0 :: Double)) :: Double)
    target (direction, net) =
        let delta = toRational net - midpoint
            weighted = if delta < 0 then delta * penalty else delta
            magnitude = min limit (max smallest (abs weighted))
         in (direction, fromRational (signum weighted * magnitude))

neuralGovernorObserveTrade ::
    NeuralGovernorConfig ->
    NeuralGovernorState ->
    NeuralGovernorPendingEntry ->
    Double ->
    NeuralGovernorState
neuralGovernorObserveTrade cfg0 state0 pending realizedReturn =
    let cfg = sanitizeConfig cfg0
        state = neuralGovernorEnsureState cfg state0
     in case neuralGovernorReward cfg realizedReturn of
            Nothing -> state
            Just reward ->
                let decision = ngpeDecision pending
                    evaluatesPolicy =
                        ngdReady decision
                            && ngdRolloutMode decision /= NeuralGovernorObserve
                    actualReturn = finiteOr 0 realizedReturn
                    candidateMultiplier = clamp 0 10 (ngdMultiplier decision)
                    baselineReturn
                        | ngdEnforced decision && candidateMultiplier > 1e-12 = actualReturn / candidateMultiplier
                        | otherwise = actualReturn
                    counterfactualReturn
                        | not evaluatesPolicy = baselineReturn
                        | ngdEnforced decision = actualReturn
                        | isJust (ngdOpenBlockReason decision) = 0
                        | otherwise = baselineReturn * candidateMultiplier
                    evaluationIncrement = if evaluatesPolicy then 1 else 0
                    evaluationTrades = ngsEvaluationTrades state + evaluationIncrement
                    baselineTotal = ngsBaselineReturn state + if evaluatesPolicy then baselineReturn else 0
                    counterfactualTotal = ngsCounterfactualReturn state + if evaluatesPolicy then counterfactualReturn else 0
                    advantage = counterfactualTotal - baselineTotal
                    newlyPromoted =
                        ngcRolloutMode cfg == NeuralGovernorEnforce
                            && not (ngsRolledBack state)
                            && isNothing (ngsPromotedAtEvaluation state)
                            && evaluationTrades >= ngcPromotionMinTrades cfg
                            && advantage >= ngcPromotionMinAdvantage cfg
                    promotedAt =
                        if newlyPromoted
                            then Just evaluationTrades
                            else ngsPromotedAtEvaluation state
                    promotionAdvantage =
                        if newlyPromoted
                            then advantage
                            else ngsPromotionAdvantage state
                    rollbackEligible =
                        case promotedAt of
                            Nothing -> False
                            Just promotedAtEvaluation ->
                                evaluationTrades - promotedAtEvaluation >= ngcRollbackMinTrades cfg
                                    && advantage - promotionAdvantage <= ngcRollbackAdvantageFloor cfg
                    rolledBack = ngsRolledBack state || rollbackEligible
                 in state
                        { ngsModel = trainOne cfg (ngsModel state) (featureVector (ngpeFeatures pending)) reward
                        , ngsLastReward = Just reward
                        , ngsEvaluationTrades = evaluationTrades
                        , ngsBaselineReturn = baselineTotal
                        , ngsCounterfactualReturn = counterfactualTotal
                        , ngsPromotedAtEvaluation = promotedAt
                        , ngsPromotionAdvantage = promotionAdvantage
                        , ngsRolledBack = rolledBack
                        }

neuralGovernorReward :: NeuralGovernorConfig -> Double -> Maybe Double
neuralGovernorReward cfg0 realizedReturn
    | not (isFiniteDouble realizedReturn) = Nothing
    | realizedReturn == 0 = Just 0
    | otherwise =
        let cfg = sanitizeConfig cfg0
            raw =
                if realizedReturn < 0
                    then realizedReturn * ngcLossPenaltyScale cfg
                    else realizedReturn
         in Just (clamp (negate (ngcRewardClip cfg)) (ngcRewardClip cfg) raw)

neuralGovernorSizingMultiplier :: NeuralGovernorDecision -> Double
neuralGovernorSizingMultiplier decision =
    if ngdEnabled decision && ngdReady decision && ngdEnforced decision
        then clamp 0 10 (ngdMultiplier decision)
        else 1

neuralGovernorOpenBlockReason :: NeuralGovernorDecision -> Maybe String
neuralGovernorOpenBlockReason decision =
    if ngdEnabled decision && ngdReady decision && ngdEnforced decision
        then ngdOpenBlockReason decision
        else Nothing

neuralGovernorHoldReason :: NeuralGovernorDecision -> Maybe String
neuralGovernorHoldReason decision =
    if ngdEnabled decision && ngdReady decision && ngdEnforced decision
        then ngdHoldReason decision
        else Nothing

neuralGovernorCounterfactualAdvantage :: NeuralGovernorState -> Double
neuralGovernorCounterfactualAdvantage state =
    finiteOr 0 (ngsCounterfactualReturn state - ngsBaselineReturn state)

neuralGovernorPromotionEligible :: NeuralGovernorConfig -> NeuralGovernorState -> Bool
neuralGovernorPromotionEligible cfg state =
    ngsEvaluationTrades state >= ngcPromotionMinTrades cfg
        && neuralGovernorCounterfactualAdvantage state >= ngcPromotionMinAdvantage cfg
        && not (ngsRolledBack state)

neuralGovernorFeatureCount :: Int
neuralGovernorFeatureCount =
    length
        ( featureVector
            NeuralGovernorFeatures
                { ngfVolatility = Nothing
                , ngfConfidence = Nothing
                , ngfTrendProbability = Nothing
                , ngfMeanReversionProbability = Nothing
                , ngfHighVolProbability = Nothing
                , ngfDrawdown = 0
                , ngfLossStreak = 0
                , ngfRollingLoss = Nothing
                , ngfDirection = 0
                , ngfBasePositionSize = 0
                , ngfMarketGovernorMultiplier = 1
                , ngfMarketGovernorBlocked = False
                , ngfSymbolFeature = 0
                , ngfMethodFeature = 0
                , ngfIntervalFeature = 0
                }
        )

neuralGovernorTextFeature :: String -> Double
neuralGovernorTextFeature raw =
    let h =
            foldl'
                (\acc c -> (acc * 16777619 + toInteger (ord c)) `mod` 1000003)
                2166136261
                (map toLower raw)
        bucket = fromInteger (h `mod` 2001) :: Double
     in bucket / 1000 - 1

featureVector :: NeuralGovernorFeatures -> [Double]
featureVector f =
    [ maybeScaled 0.5 (1 / 2) (ngfVolatility f)
    , maybe01 (ngfConfidence f)
    , maybe01 (ngfTrendProbability f)
    , maybe01 (ngfMeanReversionProbability f)
    , maybe01 (ngfHighVolProbability f)
    , clamp 0 1 (finiteOr 0 (ngfDrawdown f) * 5)
    , clamp 0 1 (fromIntegral (max 0 (ngfLossStreak f)) / 5)
    , maybeScaled 0 (10 :: Double) (ngfRollingLoss f)
    , clamp (-1) 1 (fromIntegral (signum (ngfDirection f)))
    , clamp 0 2 (finiteOr 0 (ngfBasePositionSize f))
    , clamp 0 1 (finiteOr 1 (ngfMarketGovernorMultiplier f))
    , if ngfMarketGovernorBlocked f then 1 else 0
    , clamp (-1) 1 (finiteOr 0 (ngfSymbolFeature f))
    , clamp (-1) 1 (finiteOr 0 (ngfMethodFeature f))
    , clamp (-1) 1 (finiteOr 0 (ngfIntervalFeature f))
    ]

maybe01 :: Maybe Double -> Double
maybe01 = maybe 0.5 (clamp 0 1)

maybeScaled :: Double -> Double -> Maybe Double -> Double
maybeScaled fallback scaleV =
    maybe fallback (clamp 0 1 . (* scaleV))

neuralGovernorAvoidOpenReason :: String
neuralGovernorAvoidOpenReason = "NEURAL_GOVERNOR_AVOID_OPEN"

neuralGovernorPreferHoldReason :: String
neuralGovernorPreferHoldReason = "NEURAL_GOVERNOR_PREFER_HOLD"

mkDecision ::
    NeuralGovernorConfig ->
    NeuralGovernorState ->
    Bool ->
    Bool ->
    Bool ->
    Int ->
    Double ->
    Double ->
    Maybe String ->
    Maybe String ->
    String ->
    [String] ->
    NeuralGovernorDecision
mkDecision cfg state ready enforced promoted examples score multiplier openBlockReason holdReason reason warnings =
    NeuralGovernorDecision
        { ngdEnabled = ngcEnabled cfg
        , ngdMode = ngcMode cfg
        , ngdRolloutMode = ngcRolloutMode cfg
        , ngdReady = ready
        , ngdEnforced = enforced
        , ngdPromoted = promoted
        , ngdRolledBack = ngsRolledBack state
        , ngdExamples = max 0 examples
        , ngdEvaluationTrades = max 0 (ngsEvaluationTrades state)
        , ngdCounterfactualAdvantage = neuralGovernorCounterfactualAdvantage state
        , ngdScore = finiteOr 0 score
        , ngdMultiplier = clamp 0 10 multiplier
        , ngdOpenBlockReason = openBlockReason
        , ngdHoldReason = holdReason
        , ngdReason = reason
        , ngdWarnings = warnings
        }

sanitizeConfig :: NeuralGovernorConfig -> NeuralGovernorConfig
sanitizeConfig cfg =
    let minMult = finitePositive 0.25 (ngcMinMultiplier cfg)
        maxMult = max minMult (finitePositive 1.15 (ngcMaxMultiplier cfg))
        openScoreFloor = clamp (-1) 1 (finiteOr 0 (ngcOpenScoreFloor cfg))
        holdScoreFloor = clamp openScoreFloor 1 (finiteOr 0.005 (ngcHoldScoreFloor cfg))
     in cfg
            { ngcMode = NeuralGovernorSizing
            , ngcHiddenSize = max 2 (ngcHiddenSize cfg)
            , ngcLearningRate = finitePositive 0.02 (ngcLearningRate cfg)
            , ngcL2 = finiteNonNegative 1e-4 (ngcL2 cfg)
            , ngcGradientClip = finitePositive 5 (ngcGradientClip cfg)
            , ngcRewardClip = finitePositive 0.08 (ngcRewardClip cfg)
            , ngcLossPenaltyScale = finiteNonNegative 2.5 (ngcLossPenaltyScale cfg)
            , ngcMinTrades = max 0 (ngcMinTrades cfg)
            , ngcOpenScoreFloor = openScoreFloor
            , ngcHoldScoreFloor = holdScoreFloor
            , ngcMinMultiplier = minMult
            , ngcMaxMultiplier = maxMult
            , ngcInfluence = finiteNonNegative 5 (ngcInfluence cfg)
            , ngcPromotionMinTrades = max 0 (ngcPromotionMinTrades cfg)
            , ngcPromotionMinAdvantage = finiteOr 0.01 (ngcPromotionMinAdvantage cfg)
            , ngcRollbackMinTrades = max 1 (ngcRollbackMinTrades cfg)
            , ngcRollbackAdvantageFloor = min 0 (finiteOr (-0.02) (ngcRollbackAdvantageFloor cfg))
            }

initModel :: NeuralGovernorConfig -> Int -> NeuralGovernorModel
initModel cfg inputDim0 =
    let inputDim = max 1 inputDim0
        hidden = max 2 (ngcHiddenSize cfg)
        gen = mkStdGen (ngcSeed cfg + inputDim * 101 + hidden * 17)
        vals = randomRs (-1.0, 1.0) gen
        scale fanIn fanOut = sqrt (6 / fromIntegral (max 1 (fanIn + fanOut)))
        (w1Vals, rest) = splitAt (hidden * inputDim) vals
        (w2Vals, _) = splitAt hidden rest
     in NeuralGovernorModel
            { ngmInputDim = inputDim
            , ngmHiddenSize = hidden
            , ngmExamples = 0
            , ngmW1 = scaleMatrix (scale inputDim hidden) (chunksOf inputDim w1Vals)
            , ngmB1 = replicate hidden 0
            , ngmW2 = map (* scale hidden 1) w2Vals
            , ngmB2 = 0
            }

predictScore :: NeuralGovernorModel -> [Double] -> Double
predictScore model x0 =
    let x = sanitizeFeatures (ngmInputDim model) x0
        (_, yRaw) = forwardRaw model x
     in finiteOr 0 yRaw

forwardRaw :: NeuralGovernorModel -> [Double] -> ([Double], Double)
forwardRaw model x =
    let a1 = zipWith (\row b -> tanh (dot row x + b)) (ngmW1 model) (ngmB1 model)
        yRaw = dot (ngmW2 model) a1 + ngmB2 model
     in (a1, finiteOr 0 yRaw)

trainOne :: NeuralGovernorConfig -> NeuralGovernorModel -> [Double] -> Double -> NeuralGovernorModel
trainOne cfg model feats target =
    (trainBatch cfg model [(feats, target)]){ngmExamples = ngmExamples model + 1}

-- All action gradients see the same weights. Keep the trade warmup counter
-- separate from the number of hypothetical actions in a candle.
trainBatch :: NeuralGovernorConfig -> NeuralGovernorModel -> [([Double], Double)] -> NeuralGovernorModel
trainBatch _ model [] = model
trainBatch cfg model examples =
    let backward (feats, target0) =
            let x = sanitizeFeatures (ngmInputDim model) feats
                (hidden, prediction) = forwardRaw model x
                target = clamp (negate (ngcRewardClip cfg)) (ngcRewardClip cfg) target0
                err = clipGrad cfg (prediction - target)
                delta = zipWith (\w a -> clipGrad cfg (err * w * tanhDeriv a)) (ngmW2 model) hidden
             in (map (\d -> map (* d) x) delta, delta, map (* err) hidden, err)
        (w1, b1, w2, b2) = unzip4 (map backward examples)
        update penalty old gradients =
            let mean = sum gradients / fromIntegral (length examples)
             in finiteOr old (old - ngcLearningRate cfg * clipGrad cfg (mean + penalty * old))
        weights = zipWith (update (ngcL2 cfg))
     in model
            { ngmW1 = zipWith weights (ngmW1 model) (map transpose (transpose w1))
            , ngmB1 = zipWith (update 0) (ngmB1 model) (transpose b1)
            , ngmW2 = weights (ngmW2 model) (transpose w2)
            , ngmB2 = update 0 (ngmB2 model) b2
            }

modelFinite :: NeuralGovernorModel -> Bool
modelFinite model =
    ngmInputDim model > 0
        && ngmHiddenSize model > 0
        && length (ngmW1 model) == ngmHiddenSize model
        && all ((== ngmInputDim model) . length) (ngmW1 model)
        && length (ngmB1 model) == ngmHiddenSize model
        && length (ngmW2 model) == ngmHiddenSize model
        && all isFiniteDouble (concat (ngmW1 model) ++ ngmB1 model ++ ngmW2 model ++ [ngmB2 model])

sanitizeFeatures :: Int -> [Double] -> [Double]
sanitizeFeatures inputDim feats =
    take inputDim (map (clamp (-8) 8 . finiteOr 0) feats ++ repeat 0)

clipGrad :: NeuralGovernorConfig -> Double -> Double
clipGrad cfg = clamp (negate (ngcGradientClip cfg)) (ngcGradientClip cfg)

tanhDeriv :: Double -> Double
tanhDeriv a = max 0 (1 - a * a)

dot :: [Double] -> [Double] -> Double
dot xs ys = sum (zipWith (*) xs ys)

chunksOf :: Int -> [a] -> [[a]]
chunksOf n xs
    | n <= 0 = []
    | otherwise =
        case splitAt n xs of
            ([], _) -> []
            (chunk, rest) -> chunk : chunksOf n rest

scaleMatrix :: Double -> [[Double]] -> [[Double]]
scaleMatrix scaleV = map (map (* scaleV))

finitePositive :: Double -> Double -> Double
finitePositive fallback x
    | not (isFiniteDouble x) || x <= 0 = fallback
    | otherwise = x

finiteNonNegative :: Double -> Double -> Double
finiteNonNegative fallback x
    | not (isFiniteDouble x) || x < 0 = fallback
    | otherwise = x

finiteOr :: Double -> Double -> Double
finiteOr fallback x =
    if isFiniteDouble x then x else fallback

isFiniteDouble :: Double -> Bool
isFiniteDouble x = not (isNaN x || isInfinite x)

clamp :: Double -> Double -> Double -> Double
clamp lo hi x
    | not (isFiniteDouble x) = lo
    | x < lo = lo
    | x > hi = hi
    | otherwise = x

modeCode :: NeuralGovernorMode -> String
modeCode mode =
    case mode of
        NeuralGovernorSizing -> "sizing"

parseMode :: String -> NeuralGovernorMode
parseMode _ = NeuralGovernorSizing

neuralGovernorRolloutModeCode :: NeuralGovernorRolloutMode -> String
neuralGovernorRolloutModeCode rolloutMode =
    case rolloutMode of
        NeuralGovernorObserve -> "observe"
        NeuralGovernorShadow -> "shadow"
        NeuralGovernorEnforce -> "enforce"

parseNeuralGovernorRolloutMode :: String -> Maybe NeuralGovernorRolloutMode
parseNeuralGovernorRolloutMode raw =
    case map toLower raw of
        "observe" -> Just NeuralGovernorObserve
        "shadow" -> Just NeuralGovernorShadow
        "enforce" -> Just NeuralGovernorEnforce
        _ -> Nothing

instance ToJSON NeuralGovernorMode where
    toJSON = toJSON . modeCode

instance FromJSON NeuralGovernorMode where
    parseJSON value = parseMode <$> parseJSON value

instance ToJSON NeuralGovernorRolloutMode where
    toJSON = toJSON . neuralGovernorRolloutModeCode

instance FromJSON NeuralGovernorRolloutMode where
    parseJSON value = do
        raw <- parseJSON value
        case parseNeuralGovernorRolloutMode raw of
            Just rolloutMode -> pure rolloutMode
            Nothing -> fail "neural governor rollout mode must be observe, shadow, or enforce"

instance ToJSON NeuralGovernorConfig where
    toJSON cfg =
        object
            [ "enabled" .= ngcEnabled cfg
            , "mode" .= ngcMode cfg
            , "rolloutMode" .= ngcRolloutMode cfg
            , "hiddenSize" .= ngcHiddenSize cfg
            , "learningRate" .= ngcLearningRate cfg
            , "l2" .= ngcL2 cfg
            , "gradientClip" .= ngcGradientClip cfg
            , "rewardClip" .= ngcRewardClip cfg
            , "lossPenaltyScale" .= ngcLossPenaltyScale cfg
            , "minTrades" .= ngcMinTrades cfg
            , "openScoreFloor" .= ngcOpenScoreFloor cfg
            , "holdScoreFloor" .= ngcHoldScoreFloor cfg
            , "minMultiplier" .= ngcMinMultiplier cfg
            , "maxMultiplier" .= ngcMaxMultiplier cfg
            , "influence" .= ngcInfluence cfg
            , "seed" .= ngcSeed cfg
            , "promotionMinTrades" .= ngcPromotionMinTrades cfg
            , "promotionMinAdvantage" .= ngcPromotionMinAdvantage cfg
            , "rollbackMinTrades" .= ngcRollbackMinTrades cfg
            , "rollbackAdvantageFloor" .= ngcRollbackAdvantageFloor cfg
            ]

instance FromJSON NeuralGovernorConfig where
    parseJSON =
        withObject "NeuralGovernorConfig" $ \o -> do
            let defaults = defaultNeuralGovernorConfig
            NeuralGovernorConfig
                <$> o .:? "enabled" .!= ngcEnabled defaults
                <*> o .:? "mode" .!= ngcMode defaults
                <*> o .:? "rolloutMode" .!= ngcRolloutMode defaults
                <*> o .:? "hiddenSize" .!= ngcHiddenSize defaults
                <*> o .:? "learningRate" .!= ngcLearningRate defaults
                <*> o .:? "l2" .!= ngcL2 defaults
                <*> o .:? "gradientClip" .!= ngcGradientClip defaults
                <*> o .:? "rewardClip" .!= ngcRewardClip defaults
                <*> o .:? "lossPenaltyScale" .!= ngcLossPenaltyScale defaults
                <*> o .:? "minTrades" .!= ngcMinTrades defaults
                <*> o .:? "openScoreFloor" .!= ngcOpenScoreFloor defaults
                <*> o .:? "holdScoreFloor" .!= ngcHoldScoreFloor defaults
                <*> o .:? "minMultiplier" .!= ngcMinMultiplier defaults
                <*> o .:? "maxMultiplier" .!= ngcMaxMultiplier defaults
                <*> o .:? "influence" .!= ngcInfluence defaults
                <*> o .:? "seed" .!= ngcSeed defaults
                <*> o .:? "promotionMinTrades" .!= ngcPromotionMinTrades defaults
                <*> o .:? "promotionMinAdvantage" .!= ngcPromotionMinAdvantage defaults
                <*> o .:? "rollbackMinTrades" .!= ngcRollbackMinTrades defaults
                <*> o .:? "rollbackAdvantageFloor" .!= ngcRollbackAdvantageFloor defaults

instance ToJSON NeuralGovernorFeatures where
    toJSON f =
        object
            [ "volatility" .= ngfVolatility f
            , "confidence" .= ngfConfidence f
            , "trendProbability" .= ngfTrendProbability f
            , "meanReversionProbability" .= ngfMeanReversionProbability f
            , "highVolProbability" .= ngfHighVolProbability f
            , "drawdown" .= ngfDrawdown f
            , "lossStreak" .= ngfLossStreak f
            , "rollingLoss" .= ngfRollingLoss f
            , "direction" .= ngfDirection f
            , "basePositionSize" .= ngfBasePositionSize f
            , "marketGovernorMultiplier" .= ngfMarketGovernorMultiplier f
            , "marketGovernorBlocked" .= ngfMarketGovernorBlocked f
            , "symbolFeature" .= ngfSymbolFeature f
            , "methodFeature" .= ngfMethodFeature f
            , "intervalFeature" .= ngfIntervalFeature f
            ]

instance FromJSON NeuralGovernorFeatures where
    parseJSON =
        withObject "NeuralGovernorFeatures" $ \o ->
            NeuralGovernorFeatures
                <$> o .:? "volatility"
                <*> o .:? "confidence"
                <*> o .:? "trendProbability"
                <*> o .:? "meanReversionProbability"
                <*> o .:? "highVolProbability"
                <*> o .: "drawdown"
                <*> o .: "lossStreak"
                <*> o .:? "rollingLoss"
                <*> o .: "direction"
                <*> o .: "basePositionSize"
                <*> o .: "marketGovernorMultiplier"
                <*> o .: "marketGovernorBlocked"
                <*> o .: "symbolFeature"
                <*> o .: "methodFeature"
                <*> o .: "intervalFeature"

instance ToJSON NeuralGovernorModel where
    toJSON model =
        object
            [ "inputDim" .= ngmInputDim model
            , "hiddenSize" .= ngmHiddenSize model
            , "examples" .= ngmExamples model
            , "w1" .= ngmW1 model
            , "b1" .= ngmB1 model
            , "w2" .= ngmW2 model
            , "b2" .= ngmB2 model
            ]

instance FromJSON NeuralGovernorModel where
    parseJSON =
        withObject "NeuralGovernorModel" $ \o ->
            NeuralGovernorModel
                <$> o .: "inputDim"
                <*> o .: "hiddenSize"
                <*> o .: "examples"
                <*> o .: "w1"
                <*> o .: "b1"
                <*> o .: "w2"
                <*> o .: "b2"

instance ToJSON CandleFeedback where
    toJSON f =
        let actions = [("flat" :: String, cfFlat f), ("long", cfLong f)] ++ [("short", r) | Just r <- [cfShort f]]
            winners extreme = [name | (name, r) <- actions, r == extreme (map snd actions)]
         in object
                [ "openTime" .= cfOpenTime f
                , "flat" .= cfFlat f
                , "long" .= cfLong f
                , "short" .= cfShort f
                , "best" .= winners maximum
                , "worst" .= winners minimum
                ]

instance FromJSON CandleFeedback where
    parseJSON = withObject "CandleFeedback" $ \o ->
        CandleFeedback <$> o .: "openTime" <*> o .: "flat" <*> o .: "long" <*> o .:? "short"

instance ToJSON NeuralGovernorState where
    toJSON state =
        object
            [ "model" .= ngsModel state
            , "lastReward" .= ngsLastReward state
            , "evaluationTrades" .= ngsEvaluationTrades state
            , "baselineReturn" .= ngsBaselineReturn state
            , "counterfactualReturn" .= ngsCounterfactualReturn state
            , "promotedAtEvaluation" .= ngsPromotedAtEvaluation state
            , "promotionAdvantage" .= ngsPromotionAdvantage state
            , "candleCount" .= ngsCandleCount state
            , "lastCandle" .= ngsLastCandle state
            , "rolledBack" .= ngsRolledBack state
            ]

instance FromJSON NeuralGovernorState where
    parseJSON =
        withObject "NeuralGovernorState" $ \o ->
            NeuralGovernorState
                <$> o .: "model"
                <*> o .:? "lastReward"
                <*> o .:? "evaluationTrades" .!= 0
                <*> o .:? "baselineReturn" .!= 0
                <*> o .:? "counterfactualReturn" .!= 0
                <*> o .:? "promotedAtEvaluation"
                <*> o .:? "promotionAdvantage" .!= 0
                <*> o .:? "candleCount" .!= 0
                <*> o .:? "lastCandle"
                <*> o .:? "rolledBack" .!= False

instance ToJSON NeuralGovernorDecision where
    toJSON d =
        object
            [ "enabled" .= ngdEnabled d
            , "mode" .= ngdMode d
            , "rolloutMode" .= ngdRolloutMode d
            , "ready" .= ngdReady d
            , "enforced" .= ngdEnforced d
            , "promoted" .= ngdPromoted d
            , "rolledBack" .= ngdRolledBack d
            , "examples" .= ngdExamples d
            , "evaluationTrades" .= ngdEvaluationTrades d
            , "counterfactualAdvantage" .= ngdCounterfactualAdvantage d
            , "score" .= ngdScore d
            , "multiplier" .= ngdMultiplier d
            , "openBlockReason" .= ngdOpenBlockReason d
            , "holdReason" .= ngdHoldReason d
            , "reason" .= ngdReason d
            , "warnings" .= ngdWarnings d
            ]

instance FromJSON NeuralGovernorDecision where
    parseJSON =
        withObject "NeuralGovernorDecision" $ \o ->
            NeuralGovernorDecision
                <$> o .: "enabled"
                <*> o .: "mode"
                <*> o .:? "rolloutMode" .!= NeuralGovernorShadow
                <*> o .: "ready"
                <*> o .:? "enforced" .!= False
                <*> o .:? "promoted" .!= False
                <*> o .:? "rolledBack" .!= False
                <*> o .: "examples"
                <*> o .:? "evaluationTrades" .!= 0
                <*> o .:? "counterfactualAdvantage" .!= 0
                <*> o .: "score"
                <*> o .: "multiplier"
                <*> o .:? "openBlockReason"
                <*> o .:? "holdReason"
                <*> o .: "reason"
                <*> o .:? "warnings" .!= []

instance ToJSON NeuralGovernorPendingEntry where
    toJSON pending =
        object
            [ "features" .= ngpeFeatures pending
            , "decision" .= ngpeDecision pending
            ]

instance FromJSON NeuralGovernorPendingEntry where
    parseJSON =
        withObject "NeuralGovernorPendingEntry" $ \o ->
            NeuralGovernorPendingEntry
                <$> o .: "features"
                <*> o .: "decision"
