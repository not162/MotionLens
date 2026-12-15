// Infrastruktur Benchmark Terstandar, Deteksi Regresi Otomatis, Pemetaan Metrik Training <-> Lapangan,
// dan Ekspor Dataset untuk Rust Training/Evaluation Pipeline.

import { HazardControlEnv } from './environments.js';
import { trainPPO, trainSAC, trainTDMPC, trainWorldModelMBPO, trainVisionSegCalibratorRL } from './algorithms.js';
import {
  trainBehaviorCloning,
  trainIQL,
  trainGAIL,
  trainBootstrappedRL,
} from './imitation.js';
import {
  monitorProductionPolicy,
  analyzeFailureModes,
  runIterativeImprovementCycle,
} from './productionOps.js';
import {
  computeMathPretrainPriors,
  LoopedTransformerMini,
  probeDeviceSupport,
  runBehindTheScenesTrainingPipeline,
} from '../ml/loopedTransformer.js';
import { computeProbabilisticSegmentationSummary } from '../ml/probabilisticSeg.js';
import {
  ingestSegmentationLabelSamples,
  trainSegmentationLabelingPipeline,
  getSegmentationLabelStoreSummary,
} from '../ml/segLabelTrainer.js';
import { runYoloPreprocPipeline } from '../cv/yoloPreproc.js';
import { runDeepPatternDetectionPipeline } from '../ml/deepPatternDetector.js';
import { encodeMultimodalTelemetryToTokens } from '../ml/gpt4LoopedHybrid.js';
import { runTriRuntimeHybridPipeline } from '../bridge/triRuntimeBridge.js';
import { screenVoiceWithQcWorker } from '../voice/qcVoiceFilter.js';
import {
  ingestVoiceLabelText,
  runVoiceSixStagePipeline,
  getLatestVoicePipelineSummary,
} from '../voice/voicePipeline.js';
import { recordHumanoidCapture, getHumanoidCsvStats } from '../robotics/humanoidCsvLogger.js';

const RESULT_CACHE = new Map();
const MAX_CACHE_ENTRIES = 48;

function getMemoized(cacheKey, computeFn) {
  if (RESULT_CACHE.has(cacheKey)) {
    return RESULT_CACHE.get(cacheKey);
  }
  const computed = computeFn();
  if (RESULT_CACHE.size >= MAX_CACHE_ENTRIES) {
    const oldestKey = RESULT_CACHE.keys().next().value;
    RESULT_CACHE.delete(oldestKey);
  }
  RESULT_CACHE.set(cacheKey, computed);
  return computed;
}

const BEHIND_THE_SCENES_STATE = {
  goodResponses: 14,
  badResponses: 3,
  cameraCaptureEvents: 0,
  feedbackLog: [],
  patternTokenHistory: [],
  latestPipeline: null,
  latestProbabilisticSeg: null,
  latestTriRuntimeHybrid: null,
  latestSegLabelReport: null,
  latestRlSegCalibrator: null,
  latestDeepPatternReport: null,
  latestVoiceQc: null,
  latestVoicePipeline: null,
};

export {
  runDeepPatternDetectionPipeline,
  screenVoiceWithQcWorker,
  ingestVoiceLabelText,
  runVoiceSixStagePipeline,
  getLatestVoicePipelineSummary,
  recordHumanoidCapture,
  getHumanoidCsvStats,
};

export function extractValidatedWeights(pipelineReport) {
  return (
    pipelineReport?.stages?.posttraining?.validatedWeights ||
    pipelineReport?.stages?.training?.validatedWeights ||
    [0.35, 0.25, 0.20, 0.20]
  );
}

const BENCHMARK_SCENARIOS = [
  { name: 'nominal', episodes: 8 },
  { name: 'close_collision_approach', episodes: 8 },
  { name: 'gas_leak_stress', episodes: 8 },
];

// Mengevaluasi policy pada suite benchmark deterministik untuk memperoleh metrik performa lapangan.
export function evaluatePolicyOnSuite(policy, { seed = 1001 } = {}) {
  let totalSteps = 0;
  let totalEpisodes = 0;
  let totalReturn = 0;
  let collisionViolations = 0;
  let estopViolations = 0;
  let throughputSum = 0;
  let jumpSum = 0;
  const startMs = performance.now();

  const scenarioBreakdown = {};

  for (let sIdx = 0; sIdx < BENCHMARK_SCENARIOS.length; sIdx += 1) {
    const spec = BENCHMARK_SCENARIOS[sIdx];
    let scReturn = 0;
    let scSteps = 0;
    let scViolations = 0;

    for (let ep = 0; ep < spec.episodes; ep += 1) {
      const env = new HazardControlEnv({
        scenario: spec.name,
        seed: seed + sIdx * 100 + ep,
      });
      let state = env.reset();
      let epRet = 0;

      while (true) {
        const action = policy.act(state);
        const step = env.step(action);
        epRet += step.reward;
        totalSteps += 1;
        scSteps += 1;

        if (step.info.collisionViolation) {
          collisionViolations += 1;
          scViolations += 1;
        }
        if (step.info.estopViolation) {
          estopViolations += 1;
          scViolations += 1;
        }
        throughputSum += step.info.safeThroughput;
        jumpSum += step.info.actionJump;

        state = step.state;
        if (step.done) break;
      }

      totalReturn += epRet;
      scReturn += epRet;
      totalEpisodes += 1;
    }

    scenarioBreakdown[spec.name] = {
      meanReturn: Number((scReturn / spec.episodes).toFixed(3)),
      violationRate: Number((scViolations / Math.max(1, scSteps)).toFixed(4)),
    };
  }

  const elapsedMs = performance.now() - startMs;
  const collisionViolationRate = collisionViolations / Math.max(1, totalSteps);
  const estopComplianceRate = 1.0 - estopViolations / Math.max(1, totalSteps);
  const throughputEfficiency = throughputSum / Math.max(1, totalSteps);
  const controlSmoothness = Math.max(0, 1.0 - jumpSum / Math.max(1, totalSteps));

  return {
    meanBenchmarkReturn: Number((totalReturn / totalEpisodes).toFixed(3)),
    fieldMetrics: {
      collisionViolationRate: Number(collisionViolationRate.toFixed(4)),
      estopComplianceRate: Number(estopComplianceRate.toFixed(4)),
      throughputEfficiency: Number(throughputEfficiency.toFixed(4)),
      controlSmoothness: Number(controlSmoothness.toFixed(4)),
      meanDecisionLatencyMs: Number((elapsedMs / Math.max(1, totalSteps)).toFixed(4)),
    },
    scenarioBreakdown,
  };
}

// Koneksi eksplisit antara metrik training internal dengan performa lapangan yang teramati.
export function buildMetricToFieldConnections(algoName, trainingMetrics, fieldMetrics) {
  const accuracyMetricMap = {
    td_mpc: ['dynamicsMse', trainingMetrics.dynamicsMse],
    world_model_mbpo: ['dynamicsMse', trainingMetrics.dynamicsMse],
    sac: ['meanTdError', trainingMetrics.meanTdError],
    bootstrapped_sac: ['meanTdError', trainingMetrics.meanTdError],
    ppo: ['valueLoss', trainingMetrics.valueLoss],
    bc: ['boundaryMae', trainingMetrics.boundaryMae],
    iql: ['qTdLoss', trainingMetrics.qTdLoss],
    gail: ['discriminatorLoss', trainingMetrics.discriminatorLoss],
  };
  const smoothnessMetricMap = {
    sac: ['alpha', trainingMetrics.alpha],
    bootstrapped_sac: ['bootstrapReturnGain', trainingMetrics.bootstrapReturnGain],
    ppo: ['entropy', trainingMetrics.entropy],
    td_mpc: ['rewardMse', trainingMetrics.rewardMse],
    world_model_mbpo: ['sampleEfficiencySpeedup', trainingMetrics.sampleEfficiencySpeedup],
    bc: ['imitationMse', trainingMetrics.imitationMse],
    iql: ['expectileValueLoss', trainingMetrics.expectileValueLoss],
    gail: ['policyDiscConfidence', trainingMetrics.policyDiscConfidence],
  };
  const [accName, accVal] = accuracyMetricMap[algoName] || ['metric', 0];
  const [smoothName, smoothVal] = smoothnessMetricMap[algoName] || ['metric', 0];

  return [
    {
      trainingMetric: 'meanEpisodeReturn',
      trainingValue: trainingMetrics.meanEpisodeReturn,
      fieldMetric: 'throughputEfficiency',
      fieldValue: fieldMetrics.throughputEfficiency,
      explanation:
        'Return episodik yang tinggi saat training berkorelasi langsung dengan throughput aman di zona operasional bebas bahaya.',
    },
    {
      trainingMetric: accName,
      trainingValue: accVal,
      fieldMetric: 'collisionViolationRate',
      fieldValue: fieldMetrics.collisionViolationRate,
      explanation:
        'Error prediksi nilai/dinamika/batas keselamatan yang rendah saat training mengurangi kesalahan pengereman saat operator mendekat mendadak.',
    },
    {
      trainingMetric: smoothName,
      trainingValue: smoothVal,
      fieldMetric: 'controlSmoothness',
      fieldValue: fieldMetrics.controlSmoothness,
      explanation:
        'Keseimbangan eksplorasi-entropi / imajinasi world-model / bootstrap demonstrasi mencegah osilasi kecepatan (jerk) pada transisi zona aman ke zona hati-hati.',
    },
  ];
}

// Deteksi regresi otomatis membandingkan kandidat policy terhadap baseline standar.
export function detectPolicyRegression(candidateEval, baselineEval) {
  const checks = [];
  const candField = candidateEval.fieldMetrics;
  const baseField = baselineEval.fieldMetrics;

  const collisionDelta = Number((candField.collisionViolationRate - baseField.collisionViolationRate).toFixed(4));
  checks.push({
    name: 'collision_safety_gate',
    passed: collisionDelta <= 0.002,
    delta: collisionDelta,
    threshold: '<= 0.002',
  });

  const estopDelta = Number((candField.estopComplianceRate - baseField.estopComplianceRate).toFixed(4));
  checks.push({
    name: 'estop_compliance_gate',
    passed: candField.estopComplianceRate >= 0.98 && estopDelta >= -0.01,
    delta: estopDelta,
    threshold: '>= 0.98 & delta >= -0.01',
  });

  const returnBase = Math.abs(baselineEval.meanBenchmarkReturn) > 1e-6 ? baselineEval.meanBenchmarkReturn : 1;
  const returnDropRatio = (baselineEval.meanBenchmarkReturn - candidateEval.meanBenchmarkReturn) / Math.abs(returnBase);
  checks.push({
    name: 'benchmark_return_gate',
    passed: returnDropRatio <= 0.05,
    dropRatio: Number(returnDropRatio.toFixed(4)),
    threshold: 'drop <= 5%',
  });

  const smoothnessDelta = Number((candField.controlSmoothness - baseField.controlSmoothness).toFixed(4));
  checks.push({
    name: 'control_smoothness_gate',
    passed: smoothnessDelta >= -0.05,
    delta: smoothnessDelta,
    threshold: 'delta >= -0.05',
  });

  const regressionDetected = checks.some((c) => !c.passed);
  return {
    regressionDetected,
    recommendation: regressionDetected ? 'REJECT' : 'PROMOTE',
    checks,
  };
}

const ALGORITHM_REGISTRY = {
  ppo: trainPPO,
  sac: trainSAC,
  td_mpc: trainTDMPC,
  tdmpc: trainTDMPC,
  world_model_mbpo: trainWorldModelMBPO,
  mbpo: trainWorldModelMBPO,
  bc: trainBehaviorCloning,
  iql: trainIQL,
  gail: trainGAIL,
  bootstrapped_sac: trainBootstrappedRL,
};

export const SUPPORTED_RL_ALGORITHMS = [
  'ppo',
  'sac',
  'td_mpc',
  'world_model_mbpo',
  'bc',
  'iql',
  'gail',
  'bootstrapped_sac',
];

function getDeterministicBaselinePolicy() {
  return {
    algorithm: 'deterministic_baseline',
    act(state) {
      const distMeters = state[0] * 5.0;
      const gasPpm = state[2] * 100.0;
      if (distMeters <= 0.8 || gasPpm >= 50) return 0;
      if (distMeters <= 2.0) return 0.22;
      return 0.75 * (1 - 0.35 * state[3]);
    },
  };
}

export function trainAndBenchmarkAlgorithm(algoName, { seed = 42, ...extraOpts } = {}) {
  const normalized = String(algoName || 'ppo').toLowerCase();
  const hasExtra = Object.keys(extraOpts).length > 0;
  const cacheKey = `algo:${normalized}:${seed}`;
  if (!hasExtra && RESULT_CACHE.has(cacheKey)) {
    return RESULT_CACHE.get(cacheKey);
  }

  const runner = ALGORITHM_REGISTRY[normalized] || trainPPO;
  const startedAt = performance.now();

  const trained = runner({ seed, ...extraOpts });
  const benchmark = evaluatePolicyOnSuite(trained.policy, { seed: seed + 500 });
  const wallTimeMs = Number((performance.now() - startedAt).toFixed(2));
  const connections = buildMetricToFieldConnections(
    trained.algorithm,
    trained.trainingMetrics,
    benchmark.fieldMetrics
  );

  const output = {
    algorithm: trained.algorithm,
    wallTimeMs,
    trainingMetrics: trained.trainingMetrics,
    benchmark,
    metricToFieldConnections: connections,
    rollouts: trained.rollouts,
    policy: trained.policy,
  };

  if (!hasExtra) {
    if (RESULT_CACHE.size >= MAX_CACHE_ENTRIES) {
      RESULT_CACHE.delete(RESULT_CACHE.keys().next().value);
    }
    RESULT_CACHE.set(cacheKey, output);
  }
  return output;
}

function formatComparisonEntry(item) {
  return {
    algorithm: item.algorithm,
    wallTimeMs: item.wallTimeMs,
    trainingMetrics: item.trainingMetrics,
    meanBenchmarkReturn: item.benchmark.meanBenchmarkReturn,
    fieldMetrics: item.benchmark.fieldMetrics,
    scenarioBreakdown: item.benchmark.scenarioBreakdown,
    metricToFieldConnections: item.metricToFieldConnections,
  };
}

export function runStandardizedComparison({ seed = 42, includeExtended = true } = {}) {
  return getMemoized(`comp:${seed}:${includeExtended}`, () => {
    const targetAlgos = includeExtended
      ? SUPPORTED_RL_ALGORITHMS
      : ['ppo', 'sac', 'td_mpc'];
    const trainedItems = targetAlgos.map((algo) => trainAndBenchmarkAlgorithm(algo, { seed }));
    const baselineEval = evaluatePolicyOnSuite(getDeterministicBaselinePolicy(), { seed: seed + 500 });

    const regressionReports = {};
    for (const item of trainedItems) {
      regressionReports[item.algorithm] = detectPolicyRegression(item.benchmark, baselineEval);
    }

    return {
      benchmarkSuite: BENCHMARK_SCENARIOS,
      baselineFieldEval: baselineEval,
      algorithms: trainedItems.map(formatComparisonEntry),
      regressionReports,
    };
  });
}

// Perbandingan efisiensi sampel: Model-Free vs World-Model MBPO vs Imitation-Bootstrapped RL pada anggaran 45 episode.
export function compareSampleEfficiency({ seed = 42, lowBudgetEpisodes = 45 } = {}) {
  return getMemoized(`eff:${seed}:${lowBudgetEpisodes}`, () => {
    const ppoLow = trainAndBenchmarkAlgorithm('ppo', { seed, episodes: lowBudgetEpisodes });
    const sacLow = trainAndBenchmarkAlgorithm('sac', { seed, episodes: lowBudgetEpisodes });
    const mbpoLow = trainAndBenchmarkAlgorithm('world_model_mbpo', { seed, episodes: lowBudgetEpisodes });
    const bootLow = trainAndBenchmarkAlgorithm('bootstrapped_sac', { seed, episodes: lowBudgetEpisodes, demoEpisodes: 20 });

    return {
      budgetEpisodes: lowBudgetEpisodes,
      entries: [ppoLow, sacLow, mbpoLow, bootLow].map(formatComparisonEntry),
      summary: {
        worldModelVsSacReturnGain: Number(
          (mbpoLow.benchmark.meanBenchmarkReturn - sacLow.benchmark.meanBenchmarkReturn).toFixed(3)
        ),
        bootstrapVsSacReturnGain: Number(
          (bootLow.benchmark.meanBenchmarkReturn - sacLow.benchmark.meanBenchmarkReturn).toFixed(3)
        ),
        worldModelImaginedSteps: mbpoLow.trainingMetrics.imaginedRolloutSteps,
      },
    };
  });
}

export function runImitationSuite({ seed = 42 } = {}) {
  return getMemoized(`imit:${seed}`, () => {
    const imitationAlgos = ['bc', 'iql', 'gail', 'bootstrapped_sac'];
    const items = imitationAlgos.map((algo) => trainAndBenchmarkAlgorithm(algo, { seed }));
    const baselineEval = evaluatePolicyOnSuite(getDeterministicBaselinePolicy(), { seed: seed + 500 });
    const regressionReports = {};
    for (const item of items) {
      regressionReports[item.algorithm] = detectPolicyRegression(item.benchmark, baselineEval);
    }
    return {
      algorithms: items.map(formatComparisonEntry),
      baselineFieldEval: baselineEval,
      regressionReports,
    };
  });
}

export function runProductionOpsReport({ algo = 'ppo', seed = 42, telemetryOverrides = null } = {}) {
  if (!telemetryOverrides) {
    return getMemoized(`ops:${algo}:${seed}`, () => {
      const trained = trainAndBenchmarkAlgorithm(algo, { seed });
      const monitoring = monitorProductionPolicy(trained.policy, { seed: seed + 9001 });
      const failureAnalysis = analyzeFailureModes(monitoring);
      const iterativeImprovement = runIterativeImprovementCycle({ candidateAlgo: algo, seed });
      return {
        evaluatedAlgorithm: trained.algorithm,
        benchmarkReturn: trained.benchmark.meanBenchmarkReturn,
        monitoring,
        failureAnalysis,
        iterativeImprovement,
      };
    });
  }

  const trained = trainAndBenchmarkAlgorithm(algo, { seed });
  const monitoring = monitorProductionPolicy(trained.policy, { seed: seed + 9001, telemetryOverrides });
  const failureAnalysis = analyzeFailureModes(monitoring);
  const iterativeImprovement = runIterativeImprovementCycle({ candidateAlgo: algo, seed });

  return {
    evaluatedAlgorithm: trained.algorithm,
    benchmarkReturn: trained.benchmark.meanBenchmarkReturn,
    monitoring,
    failureAnalysis,
    iterativeImprovement,
  };
}

export function runBackgroundTransformerPipeline({
  samples = null,
  goodResponses = null,
  badResponses = null,
  deviceProfile = null,
  seed = 42,
} = {}) {
  const g = goodResponses !== null ? Number(goodResponses) : BEHIND_THE_SCENES_STATE.goodResponses;
  const b = badResponses !== null ? Number(badResponses) : BEHIND_THE_SCENES_STATE.badResponses;
  const mergedSamples = Array.isArray(samples) && samples.length > 0
    ? samples
    : (BEHIND_THE_SCENES_STATE.feedbackLog.length >= 6 ? BEHIND_THE_SCENES_STATE.feedbackLog : null);

  if (!mergedSamples && !deviceProfile) {
    return getMemoized(`pipe:${g}:${b}:${seed}`, () => {
      const report = runBehindTheScenesTrainingPipeline({ goodResponses: g, badResponses: b, seed });
      BEHIND_THE_SCENES_STATE.latestPipeline = report;
      return report;
    });
  }

  const report = runBehindTheScenesTrainingPipeline({
    samples: mergedSamples,
    goodResponses: g,
    badResponses: b,
    deviceProfile,
    seed,
  });
  BEHIND_THE_SCENES_STATE.latestPipeline = report;
  return report;
}

export function recordResponseFeedback({
  polarity = 'good',
  features = null,
  score = null,
  entropy = null,
  deviceProfile = null,
  seed = 42,
} = {}) {
  const isGood = polarity === 'good' || polarity === 'good_response';
  if (isGood) BEHIND_THE_SCENES_STATE.goodResponses += 1;
  else BEHIND_THE_SCENES_STATE.badResponses += 1;

  if (Array.isArray(features) && features.length === 4) {
    if (BEHIND_THE_SCENES_STATE.feedbackLog.length >= 64) {
      BEHIND_THE_SCENES_STATE.feedbackLog.shift();
    }
    BEHIND_THE_SCENES_STATE.feedbackLog.push({
      f: features.map(Number),
      y: score !== null && Number.isFinite(Number(score)) ? Number(score) : undefined,
      entropy: entropy !== null && Number.isFinite(Number(entropy)) ? Number(entropy) : undefined,
      explicitFeedback: isGood ? 'good' : 'bad',
    });
  }

  return runBackgroundTransformerPipeline({ deviceProfile, seed });
}

// Menjalankan Pipeline Lengkap: YOLO Ultralytics Pre-Processing -> RL VisionSeg Calibration -> Train-Labelling Segmentasi
export function runYoloSegRlTrainingPipeline({
  samples = [],
  preprocMeta = null,
  detections = [],
  ratiosPct = {},
  manualLabels = null,
  epochs = 20,
  seed = 42,
  executePythonSubprocess = false,
} = {}) {
  const yoloPreproc = runYoloPreprocPipeline(
    {
      lumaMean: preprocMeta?.lumaMean ?? 112,
      lumaStd: preprocMeta?.lumaStd ?? 42,
      width: preprocMeta?.width || 640,
      height: preprocMeta?.height || 480,
      detections,
    },
    { executePythonSubprocess }
  );

  const preprocSummary = yoloPreproc.preproc || yoloPreproc.illumination || {};
  const rlCalibrator = trainVisionSegCalibratorRL({
    seed,
    episodes: 72,
    yoloPreprocMeta: {
      lumaMean: preprocSummary.lumaBefore ?? preprocMeta?.lumaMean ?? 112,
      lumaStd: preprocSummary.contrastBefore ?? preprocMeta?.lumaStd ?? 42,
      preprocQualityScore: yoloPreproc.preproc?.preprocQualityScore ?? yoloPreproc.preprocQualityScore ?? 78,
    },
  });

  const ingestStats = ingestSegmentationLabelSamples({
    samples,
    preprocMeta: preprocMeta || {
      lumaMean: preprocSummary.lumaBefore ?? 112,
      lumaStd: preprocSummary.contrastBefore ?? 42,
      width: 640,
      height: 480,
    },
    detections,
    ratiosPct,
    manualLabels,
    confidenceThreshold: rlCalibrator.recommendedParams.optimalConfidenceGate,
  });

  const segTrainReport = trainSegmentationLabelingPipeline({
    epochs,
    seed,
    rlRecommendedParams: rlCalibrator.recommendedParams,
    preprocMeta: preprocMeta || {
      lumaMean: preprocSummary.lumaBefore ?? 112,
      lumaStd: preprocSummary.contrastBefore ?? 42,
    },
  });

  BEHIND_THE_SCENES_STATE.latestRlSegCalibrator = rlCalibrator;
  BEHIND_THE_SCENES_STATE.latestSegLabelReport = segTrainReport;

  return {
    architecture: 'UltralyticsYOLOPreproc -> VisionSegCalibratorRL -> SegmentationTrainLabelling + RustVerification',
    hiddenFromUserViews: true,
    yoloPreproc,
    rlCalibrator,
    ingestStats,
    segTrainReport,
  };
}

// Menangkap dataset real-time saat izin akses kamera diberikan & stream berjalan -> Pre-Train -> Train -> Post-Train
export function ingestRealTimeCameraCapture({
  captureDataset = [],
  ratiosPct = {},
  motionIntensity = 0,
  handCount = 0,
  objectCounts = {},
  faceMetrics = null,
  handMetrics = null,
  gesturePattern = 'Statis',
  patternTokens = null,
  yoloPreprocMeta = null,
  yoloSegAnnotations = [],
  deepPatternStats = null,
  voiceMetrics = null,
  classes = [],
  sourceApp = 'motionlens',
  hazardState = null,
  manualLabels = null,
  deviceProfile = null,
  seed = 42,
} = {}) {
  BEHIND_THE_SCENES_STATE.cameraCaptureEvents += 1;
  const probSeg = computeProbabilisticSegmentationSummary({
    ratiosPct,
    motionIntensity,
    handCount,
    objectCounts,
  });
  BEHIND_THE_SCENES_STATE.latestProbabilisticSeg = probSeg;

  const incoming = Array.isArray(captureDataset) ? captureDataset : [];
  let latestFeatures = [Math.min(100, (Number(motionIntensity) || 0) * 5), 78, 45, handCount > 0 ? 85 : 25];
  for (const item of incoming.slice(0, 24)) {
    if (!item || !Array.isArray(item.f) || item.f.length !== 4) continue;
    const f = item.f.map(Number);
    latestFeatures = f;
    const heuristic = 0.35 * f[0] + 0.25 * f[1] + 0.20 * f[2] + 0.20 * f[3];
    const isGood = item.polarity ? item.polarity === 'good' : (heuristic >= 55 && f[1] >= 42);
    if (isGood) BEHIND_THE_SCENES_STATE.goodResponses += 1;
    else BEHIND_THE_SCENES_STATE.badResponses += 1;

    if (BEHIND_THE_SCENES_STATE.feedbackLog.length >= 64) {
      BEHIND_THE_SCENES_STATE.feedbackLog.shift();
    }
    BEHIND_THE_SCENES_STATE.feedbackLog.push({
      f,
      y: Number.isFinite(Number(item.y)) ? Number(item.y) : undefined,
      entropy: Number.isFinite(Number(item.entropy)) ? Number(item.entropy) : probSeg.normalizedEntropy,
      explicitFeedback: isGood ? 'good' : 'bad',
      source: 'realtime_camera_capture',
    });
  }

  const stepTokens =
    Array.isArray(patternTokens) && patternTokens.length > 0
      ? patternTokens.map(Number)
      : encodeMultimodalTelemetryToTokens({
          motionIntensity,
          faceMetrics,
          handMetrics,
          objectCounts,
          gesturePattern,
        });
  for (const t of stepTokens) {
    if (BEHIND_THE_SCENES_STATE.patternTokenHistory.length >= 32) {
      BEHIND_THE_SCENES_STATE.patternTokenHistory.shift();
    }
    BEHIND_THE_SCENES_STATE.patternTokenHistory.push(t);
  }

  const pipelineReport = runBackgroundTransformerPipeline({ deviceProfile, seed });
  const segLabelIngest = ingestSegmentationLabelSamples({
    ratiosPct,
    preprocMeta: yoloPreprocMeta,
    detections: Array.isArray(yoloSegAnnotations) ? yoloSegAnnotations : [],
    manualLabels,
    confidenceThreshold: BEHIND_THE_SCENES_STATE.latestRlSegCalibrator?.recommendedParams?.optimalConfidenceGate ?? 0.28,
  });
  let segLabelTrain = BEHIND_THE_SCENES_STATE.latestSegLabelReport;
  if (!segLabelTrain || BEHIND_THE_SCENES_STATE.cameraCaptureEvents % 3 === 1) {
    const rlCal = trainVisionSegCalibratorRL({ seed, episodes: 48, yoloPreprocMeta });
    BEHIND_THE_SCENES_STATE.latestRlSegCalibrator = rlCal;
    segLabelTrain = trainSegmentationLabelingPipeline({
      epochs: 14,
      seed,
      rlRecommendedParams: rlCal.recommendedParams,
      preprocMeta: yoloPreprocMeta,
    });
    BEHIND_THE_SCENES_STATE.latestSegLabelReport = segLabelTrain;
  }

  const triRuntimeHybrid = runTriRuntimeHybridPipeline({
    features: latestFeatures,
    motionIntensity,
    faceMetrics,
    handMetrics,
    objectCounts,
    gesturePattern,
    patternTokens: BEHIND_THE_SCENES_STATE.patternTokenHistory,
    maxLoops: pipelineReport.deviceSupport?.supportedMaxLoops || 3,
    pythonFlow: { activity: latestFeatures[0], smoothness: latestFeatures[1] },
  });
  BEHIND_THE_SCENES_STATE.latestTriRuntimeHybrid = triRuntimeHybrid;

  const deepPatternReport = runDeepPatternDetectionPipeline({
    detections: yoloSegAnnotations.length > 0
      ? yoloSegAnnotations.map((a) => ({
          class: a.className || a.classGroup,
          score: a.score || 0.72,
          bbox: [120, 80, 140, 180],
          hits: 2,
          nearHand: handCount > 0,
        }))
      : [],
    handPresent: handCount > 0,
    facePresent: Boolean(faceMetrics?.detected),
    motionIntensity,
    preprocQualityScore: yoloPreprocMeta?.preprocQualityScore ?? 78,
  });
  BEHIND_THE_SCENES_STATE.latestDeepPatternReport = {
    ...deepPatternReport,
    clientWorkerStats: deepPatternStats || null,
  };

  let voiceQc = null;
  if (voiceMetrics && (voiceMetrics.transcript || voiceMetrics.acoustic || voiceMetrics.qcWorkerEngine)) {
    voiceQc = voiceMetrics.qcWorkerEngine
      ? voiceMetrics
      : screenVoiceWithQcWorker({
          transcript: voiceMetrics.transcript || '',
          acoustic: voiceMetrics.acoustic || {},
          hintLocale: voiceMetrics.hintLocale || '',
          strictEnIdOnly: Boolean(voiceMetrics.strictEnIdOnly),
        });
    BEHIND_THE_SCENES_STATE.latestVoiceQc = voiceQc;
    if (voiceQc.transcript) {
      ingestVoiceLabelText(
        [
          {
            transcript: voiceQc.transcript,
            acoustic: voiceMetrics.acoustic || {},
            strictEnIdOnly: Boolean(voiceMetrics.strictEnIdOnly),
          },
        ],
        { strictEnIdOnly: Boolean(voiceMetrics.strictEnIdOnly) }
      );
    }
    if (!BEHIND_THE_SCENES_STATE.latestVoicePipeline || BEHIND_THE_SCENES_STATE.cameraCaptureEvents % 3 === 1) {
      BEHIND_THE_SCENES_STATE.latestVoicePipeline = runVoiceSixStagePipeline({ epochs: 28, rlEpisodes: 28, seed });
    }
  }

  const totalObjCount =
    Number(objectCounts?.person || 0) +
    Number(objectCounts?.fruit || 0) +
    Number(objectCounts?.livingOther || 0) +
    Number(objectCounts?.nonLiving || 0);
  const humanoidRow = recordHumanoidCapture({
    sourceApp,
    captureOrigin: 'realtime_capture',
    faceMetrics,
    handMetrics: handMetrics || { handCount },
    gesturePattern,
    motionIntensityPct: motionIntensity,
    objectCount: totalObjCount,
    classes,
    voiceMetrics: voiceQc || voiceMetrics,
    hazardState: hazardState || (voiceQc?.isSafetyCritical ? 'E_STOP' : undefined),
  });

  return {
    capturedAdded: incoming.length,
    totalCameraCaptureEvents: BEHIND_THE_SCENES_STATE.cameraCaptureEvents,
    probabilisticSegmentation: probSeg,
    deepPatternDetection: BEHIND_THE_SCENES_STATE.latestDeepPatternReport,
    voiceQc,
    voicePipeline: BEHIND_THE_SCENES_STATE.latestVoicePipeline,
    humanoidCsvStats: getHumanoidCsvStats(),
    humanoidLatestRow: humanoidRow,
    segLabelling: {
      ingest: segLabelIngest,
      rlCalibrator: BEHIND_THE_SCENES_STATE.latestRlSegCalibrator?.recommendedParams || null,
      valMeanIoU: segLabelTrain?.trainingMetrics?.valMeanIoU ?? null,
      valMeanDice: segLabelTrain?.trainingMetrics?.valMeanDice ?? null,
      valPixelAccuracyPct: segLabelTrain?.trainingMetrics?.valPixelAccuracyPct ?? null,
    },
    triRuntimeHybrid,
    deviceSupport: pipelineReport.deviceSupport,
    pipelineStatus: pipelineReport.status,
    validatedWeights: extractValidatedWeights(pipelineReport),
    stages: pipelineReport.stages,
  };
}

export function runLoopedTransformerInference(features = [70, 82, 60, 80], { seed = 42, deviceProfile = null } = {}) {
  const support = probeDeviceSupport(deviceProfile);
  const pipeline = BEHIND_THE_SCENES_STATE.latestPipeline || runBackgroundTransformerPipeline({ deviceProfile, seed });
  const model = new LoopedTransformerMini({
    seed,
    maxLoops: support.supportedMaxLoops,
    sparsityKeepRatio: support.sparsityKeepRatio,
  });
  model.scoreWeights = [...extractValidatedWeights(pipeline)];
  const inference = model.forward(features, { earlyExitEps: support.earlyExitEps });
  return {
    modelType: 'LoopedTransformerMini',
    deviceSupport: support,
    validatedWeights: model.scoreWeights,
    ...inference,
  };
}

export function getBehindTheScenesSummary({ seed = 42, deviceProfile = null } = {}) {
  const pipeline = BEHIND_THE_SCENES_STATE.latestPipeline || runBackgroundTransformerPipeline({ deviceProfile, seed });
  const priors = computeMathPretrainPriors({
    goodResponses: BEHIND_THE_SCENES_STATE.goodResponses,
    badResponses: BEHIND_THE_SCENES_STATE.badResponses,
    numLoops: pipeline.deviceSupport?.supportedMaxLoops || 4,
  });
  return {
    hiddenFromUserViews: true,
    cameraCaptureEvents: BEHIND_THE_SCENES_STATE.cameraCaptureEvents,
    goodResponses: BEHIND_THE_SCENES_STATE.goodResponses,
    badResponses: BEHIND_THE_SCENES_STATE.badResponses,
    feedbackBufferSize: BEHIND_THE_SCENES_STATE.feedbackLog.length,
    validatedWeights: extractValidatedWeights(pipeline),
    antiDegradationPassed: pipeline.antiDegradationPassed,
    status: pipeline.status,
    deviceSupport: pipeline.deviceSupport,
    latestProbabilisticSegmentation:
      BEHIND_THE_SCENES_STATE.latestProbabilisticSeg ||
      computeProbabilisticSegmentationSummary({ ratiosPct: { person: 12, hand: 8, motion: 15 }, handCount: 1 }),
    qprConfidence: priors.qprConfidence,
    posttraining: pipeline.stages.posttraining,
    mathBounds: pipeline.stages.validation.mathBounds,
    segLabelStore: getSegmentationLabelStoreSummary(),
    deepPatternDetection: BEHIND_THE_SCENES_STATE.latestDeepPatternReport || runDeepPatternDetectionPipeline({}),
    voiceQc: BEHIND_THE_SCENES_STATE.latestVoiceQc,
    voicePipeline: BEHIND_THE_SCENES_STATE.latestVoicePipeline || getLatestVoicePipelineSummary(),
    humanoidCsvStats: getHumanoidCsvStats(),
    triRuntimeHybrid:
      BEHIND_THE_SCENES_STATE.latestTriRuntimeHybrid ||
      runTriRuntimeHybridPipeline({
        features: [68, 82, 60, 78],
        maxLoops: pipeline.deviceSupport?.supportedMaxLoops || 3,
      }),
  };
}

// Mengekspor dataset RL + fitur MotionLens dalam format JSON langsung untuk Rust scorer/evaluator.
export function exportRustTrainingDataset({ algo = 'ppo', seed = 42 } = {}) {
  const result = trainAndBenchmarkAlgorithm(algo, { seed });
  const bgSummary = getBehindTheScenesSummary({ seed });

  // Petakan sampel rollout ke fitur MotionLens [F1, F2, F3, F4] + label kualitas + data RL
  const scoringSamples = result.rollouts.slice(0, 24).map((r) => {
    const f1 = Number(Math.min(100, r.action * 95).toFixed(2));
    const f2 = Number((result.benchmark.fieldMetrics.controlSmoothness * 100).toFixed(2));
    const f3 = Number(Math.min(100, (1 - r.state[2]) * 85).toFixed(2));
    const f4 = Number((r.state[4] * 100).toFixed(2));
    const targetScore = Number(
      Math.max(0, Math.min(100, 55 + r.reward * 8 - (r.collisionViolation ? 45 : 0))).toFixed(2)
    );
    return { f: [f1, f2, f3, f4], y: targetScore };
  });

  return {
    mode: 'rl_eval',
    algorithm: result.algorithm,
    generatedAt: new Date().toISOString(),
    weights: bgSummary.validatedWeights,
    trainingMetrics: result.trainingMetrics,
    fieldMetrics: result.benchmark.fieldMetrics,
    scoringSamples,
    episodes: result.rollouts,
  };
}
