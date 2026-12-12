// Infrastruktur Benchmark Terstandar, Deteksi Regresi Otomatis, Pemetaan Metrik Training <-> Lapangan,
// dan Ekspor Dataset untuk Rust Training/Evaluation Pipeline.

import { HazardControlEnv } from './environments.js';
import { trainPPO, trainSAC, trainTDMPC } from './algorithms.js';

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
  const connections = [
    {
      trainingMetric: 'meanEpisodeReturn',
      trainingValue: trainingMetrics.meanEpisodeReturn,
      fieldMetric: 'throughputEfficiency',
      fieldValue: fieldMetrics.throughputEfficiency,
      explanation:
        'Return episodik yang tinggi saat training berkorelasi langsung dengan throughput aman di zona operasional bebas bahaya.',
    },
    {
      trainingMetric: algoName === 'td_mpc' ? 'dynamicsMse' : algoName === 'sac' ? 'meanTdError' : 'valueLoss',
      trainingValue:
        algoName === 'td_mpc'
          ? trainingMetrics.dynamicsMse
          : algoName === 'sac'
            ? trainingMetrics.meanTdError
            : trainingMetrics.valueLoss,
      fieldMetric: 'collisionViolationRate',
      fieldValue: fieldMetrics.collisionViolationRate,
      explanation:
        'Error prediksi nilai/dinamika yang rendah selama training mengurangi kesalahan pengereman saat operator mendekat mendadak.',
    },
    {
      trainingMetric: algoName === 'sac' ? 'alpha' : algoName === 'ppo' ? 'entropy' : 'rewardMse',
      trainingValue:
        algoName === 'sac'
          ? trainingMetrics.alpha
          : algoName === 'ppo'
            ? trainingMetrics.entropy
            : trainingMetrics.rewardMse,
      fieldMetric: 'controlSmoothness',
      fieldValue: fieldMetrics.controlSmoothness,
      explanation:
        'Keseimbangan eksplorasi-entropi / akurasi reward mencegah osilasi kecepatan (jerk) pada transisi zona aman ke zona hati-hati.',
    },
  ];
  return connections;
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

export function trainAndBenchmarkAlgorithm(algoName, { seed = 42 } = {}) {
  const normalized = String(algoName || 'ppo').toLowerCase();
  const startedAt = performance.now();

  let trained;
  if (normalized === 'sac') {
    trained = trainSAC({ seed });
  } else if (normalized === 'td_mpc' || normalized === 'tdmpc') {
    trained = trainTDMPC({ seed });
  } else {
    trained = trainPPO({ seed });
  }

  const benchmark = evaluatePolicyOnSuite(trained.policy, { seed: seed + 500 });
  const wallTimeMs = Number((performance.now() - startedAt).toFixed(2));
  const connections = buildMetricToFieldConnections(
    trained.algorithm,
    trained.trainingMetrics,
    benchmark.fieldMetrics
  );

  return {
    algorithm: trained.algorithm,
    wallTimeMs,
    trainingMetrics: trained.trainingMetrics,
    benchmark,
    metricToFieldConnections: connections,
    rollouts: trained.rollouts,
  };
}

export function runStandardizedComparison({ seed = 42 } = {}) {
  const ppo = trainAndBenchmarkAlgorithm('ppo', { seed });
  const sac = trainAndBenchmarkAlgorithm('sac', { seed });
  const tdMpc = trainAndBenchmarkAlgorithm('td_mpc', { seed });

  const results = [ppo, sac, tdMpc].map((item) => ({
    algorithm: item.algorithm,
    wallTimeMs: item.wallTimeMs,
    trainingMetrics: item.trainingMetrics,
    meanBenchmarkReturn: item.benchmark.meanBenchmarkReturn,
    fieldMetrics: item.benchmark.fieldMetrics,
    scenarioBreakdown: item.benchmark.scenarioBreakdown,
    metricToFieldConnections: item.metricToFieldConnections,
  }));

  // Baseline konservatif deterministik (untuk deteksi regresi)
  const deterministicBaselinePolicy = {
    act(state) {
      const distMeters = state[0] * 5.0;
      const gasPpm = state[2] * 100.0;
      if (distMeters <= 0.8 || gasPpm >= 50) return 0;
      if (distMeters <= 2.0) return 0.22;
      return 0.75 * (1 - 0.35 * state[3]);
    },
  };
  const baselineEval = evaluatePolicyOnSuite(deterministicBaselinePolicy, { seed: seed + 500 });

  const regressionReports = {
    ppo: detectPolicyRegression(ppo.benchmark, baselineEval),
    sac: detectPolicyRegression(sac.benchmark, baselineEval),
    td_mpc: detectPolicyRegression(tdMpc.benchmark, baselineEval),
  };

  return {
    benchmarkSuite: BENCHMARK_SCENARIOS,
    baselineFieldEval: baselineEval,
    algorithms: results,
    regressionReports,
  };
}

// Mengekspor dataset RL + fitur MotionLens dalam format JSON langsung untuk Rust scorer/evaluator.
export function exportRustTrainingDataset({ algo = 'ppo', seed = 42 } = {}) {
  const result = trainAndBenchmarkAlgorithm(algo, { seed });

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
    weights: [0.35, 0.25, 0.2, 0.2],
    trainingMetrics: result.trainingMetrics,
    fieldMetrics: result.benchmark.fieldMetrics,
    scoringSamples,
    episodes: result.rollouts,
  };
}
