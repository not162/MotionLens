// Infrastruktur Operasi RL di Lingkungan Produksi (Production RLOps):
// 1. Live Production Monitoring & OOD Distribution Shift Tracking
// 2. Automated Failure Mode Taxonomy & Root-Cause Analysis
// 3. Closed-Loop Iterative Improvement (Failure Replay -> LfD Correction -> World-Model/RL Fine-Tune -> Safety Gate)

import { HazardControlEnv, createRng } from './environments.js';
import { trainBehaviorCloning, collectExpertDemonstrations } from './imitation.js';
import { trainPPO, trainSAC, trainTDMPC, trainWorldModelMBPO } from './algorithms.js';

function percentile(values, p) {
  if (!values.length) return 0;
  const sorted = [...values].sort((a, b) => a - b);
  const idx = Math.min(sorted.length - 1, Math.floor((p / 100) * sorted.length));
  return sorted[idx];
}

// Mengevaluasi metrik pemantauan produksi (termasuk skenario stress / OOD shift) untuk policy terpasang.
export function monitorProductionPolicy(policy, { seed = 9001, telemetryOverrides = null } = {}) {
  const prodScenarios = [
    'nominal',
    'nominal',
    'close_collision_approach',
    'close_collision_approach',
    'gas_leak_stress',
  ];
  const latenciesMs = [];
  const failureEvents = [];

  let totalSteps = 0;
  let rewardSum = 0;
  let collisionCount = 0;
  let estopCount = 0;
  let cautionCount = 0;
  let oodCount = 0;
  let chatterCount = 0;

  for (let sIdx = 0; sIdx < prodScenarios.length; sIdx += 1) {
    const scenario = prodScenarios[sIdx];
    const env = new HazardControlEnv({ scenario, seed: seed + sIdx * 131 });
    let state = env.reset();
    let prevAct = 0;

    while (true) {
      const t0 = performance.now();
      const action = policy.act(state);
      const dt = performance.now() - t0;
      latenciesMs.push(dt);

      const step = env.step(action);
      totalSteps += 1;
      rewardSum += step.reward;

      // Deteksi state di luar amplop nominal (Out-of-Distribution / boundary shift)
      const isOod = state[0] < 0.22 || state[2] > 0.45 || (state[1] > 0.72 && state[4] > 0.65);
      if (isOod) oodCount += 1;

      const actionDelta = Math.abs(action - prevAct);
      prevAct = action;
      if (actionDelta > 0.35) chatterCount += 1;

      if (step.info.collisionViolation) {
        collisionCount += 1;
        failureEvents.push({
          mode: 'DELAYED_BRAKING_BOUNDARY',
          scenario,
          distanceMeters: step.info.distanceMeters,
          gasPpm: step.info.gasPpm,
          commandedAction: Number(action.toFixed(4)),
          ood: isOod,
        });
      } else if (step.info.estopViolation) {
        estopCount += 1;
        failureEvents.push({
          mode: 'GAS_ESTOP_THRESHOLD_LAG',
          scenario,
          distanceMeters: step.info.distanceMeters,
          gasPpm: step.info.gasPpm,
          commandedAction: Number(action.toFixed(4)),
          ood: isOod,
        });
      } else if (step.info.cautionViolation) {
        cautionCount += 1;
        failureEvents.push({
          mode: isOod ? 'OOD_SENSOR_DRIFT' : 'CAUTION_OVERSPEED',
          scenario,
          distanceMeters: step.info.distanceMeters,
          gasPpm: step.info.gasPpm,
          commandedAction: Number(action.toFixed(4)),
          ood: isOod,
        });
      } else if (actionDelta > 0.35) {
        failureEvents.push({
          mode: 'OSCILLATORY_CHATTER',
          scenario,
          distanceMeters: step.info.distanceMeters,
          commandedAction: Number(action.toFixed(4)),
          actionDelta: Number(actionDelta.toFixed(4)),
        });
      }

      state = step.state;
      if (step.done) break;
    }
  }

  // Opsional injeksi sampel telemetri live nyata dari operator/edge jika dikirim
  if (Array.isArray(telemetryOverrides)) {
    for (const sample of telemetryOverrides.slice(0, 20)) {
      const s = [
        Math.min(1, Math.max(0, Number(sample.distanceMeters ?? 3) / 5)),
        0.5,
        Math.min(1, Math.max(0, Number(sample.gasPpm ?? 5) / 100)),
        Math.min(1, Math.max(0, Number(sample.stressScore ?? 0.1))),
        Math.min(1, Math.max(0, Number(sample.intentRisk ?? 0.1))),
      ];
      const act = policy.act(s);
      if ((s[0] * 5 <= 0.8 || s[2] * 100 >= 50) && act > 0.08) {
        collisionCount += 1;
        totalSteps += 1;
        failureEvents.push({
          mode: 'LIVE_EDGE_SAFETY_BREACH',
          scenario: 'live_telemetry',
          distanceMeters: Number((s[0] * 5).toFixed(2)),
          gasPpm: Number((s[2] * 100).toFixed(1)),
          commandedAction: Number(act.toFixed(4)),
        });
      }
    }
  }

  const collisionViolationRate = collisionCount / Math.max(1, totalSteps);
  const estopComplianceRate = 1.0 - estopCount / Math.max(1, totalSteps);
  const oodRate = oodCount / Math.max(1, totalSteps);
  const chatterRate = chatterCount / Math.max(1, totalSteps);
  const meanReward = rewardSum / Math.max(1, totalSteps);

  let deploymentStatus = 'HEALTHY';
  if (collisionViolationRate > 0.015 || estopComplianceRate < 0.985) {
    deploymentStatus = 'ROLLBACK_TRIGGERED';
  } else if (cautionCount > 3 || chatterRate > 0.15) {
    deploymentStatus = 'DEGRADED_CANARY';
  }

  return {
    algorithm: policy.algorithm || 'unknown',
    deploymentStatus,
    sla: {
      maxCollisionViolationRate: 0.015,
      minEstopComplianceRate: 0.985,
      maxChatterRate: 0.15,
    },
    metrics: {
      totalMonitoredSteps: totalSteps,
      meanStepReward: Number(meanReward.toFixed(4)),
      collisionViolationRate: Number(collisionViolationRate.toFixed(4)),
      estopComplianceRate: Number(estopComplianceRate.toFixed(4)),
      cautionOverspeedCount: cautionCount,
      oodStateFraction: Number(oodRate.toFixed(4)),
      chatterRate: Number(chatterRate.toFixed(4)),
      p95InferenceLatencyMs: Number(percentile(latenciesMs, 95).toFixed(4)),
    },
    failureEvents,
  };
}

// Mengelompokkan kegagalan produksi menjadi taksonomi akar masalah & skenario perbaikan terarah.
export function analyzeFailureModes(monitoringReport) {
  const counts = {};
  const exemplars = {};
  const recommendedScenarios = new Set();

  for (const evt of monitoringReport.failureEvents || []) {
    counts[evt.mode] = (counts[evt.mode] || 0) + 1;
    if (!exemplars[evt.mode]) exemplars[evt.mode] = evt;
    if (evt.scenario && evt.scenario !== 'live_telemetry') {
      recommendedScenarios.add(evt.scenario);
    }
  }

  const rankedModes = Object.entries(counts)
    .sort((a, b) => b[1] - a[1])
    .map(([mode, count]) => ({
      mode,
      count,
      exemplar: exemplars[mode],
      remediationHint:
        mode === 'DELAYED_BRAKING_BOUNDARY' || mode === 'LIVE_EDGE_SAFETY_BREACH'
          ? 'Tambah demonstrasi ahli di batas jarak 0.8–1.2m dan tingkatkan penalti hazard pada World-Model.'
          : mode === 'GAS_ESTOP_THRESHOLD_LAG'
            ? 'Perkuat bobot batas gas (<48 ppm) lewat Behavior Cloning berbobot batas sebelum fine-tuning.'
            : 'Turunkan step jump melalui smoothness regularizer dan replay skenario OOD.',
    }));

  if (recommendedScenarios.size === 0) {
    recommendedScenarios.add('close_collision_approach');
    recommendedScenarios.add('gas_leak_stress');
  }

  return {
    totalIncidents: (monitoringReport.failureEvents || []).length,
    deploymentStatus: monitoringReport.deploymentStatus,
    rankedFailureModes: rankedModes,
    recommendedReplayScenarios: Array.from(recommendedScenarios),
  };
}

// Siklus perbaikan iteratif penuh:
// Monitor V1 -> Analisis Akar Kegagalan -> Kumpul Demonstrasi Korektif -> Bootstrap BC + Fine-Tune World-Model/SAC -> Gate Canary->Prod
export function runIterativeImprovementCycle({ candidateAlgo = 'ppo', seed = 42 } = {}) {
  const algo = String(candidateAlgo || 'ppo').toLowerCase();
  const baseRunner =
    algo === 'sac' ? trainSAC : algo === 'td_mpc' ? trainTDMPC : algo === 'world_model_mbpo' ? trainWorldModelMBPO : trainPPO;

  // V1: Kebijakan awal sebelum perbaikan iteratif
  const v1Trained = baseRunner({ seed });
  const v1Monitor = monitorProductionPolicy(v1Trained.policy, { seed: seed + 9001 });
  const failureAnalysis = analyzeFailureModes(v1Monitor);

  // V2: Skenario terarah sesuai failure analysis + demonstrasi korektif -> BC Bootstrap -> World-Model MBPO Fine-Tune
  const hardScenarios = Array.from(
    new Set([...failureAnalysis.recommendedReplayScenarios, 'close_collision_approach', 'gas_leak_stress', 'nominal'])
  );
  const correctiveDemos = collectExpertDemonstrations({
    episodes: 28,
    seed: seed + 55,
    scenarios: hardScenarios,
  });
  const bcBootstrap = trainBehaviorCloning({
    demonstrations: correctiveDemos,
    epochs: 50,
    boundaryWeight: 2.8,
    seed: seed + 55,
  });

  const v2FineTuned = trainWorldModelMBPO({
    episodes: 60,
    seed: seed + 123,
    initialActorWeights: bcBootstrap.policy.weights,
    scenarios: hardScenarios,
  });
  v2FineTuned.policy.algorithm = `${algo}_iter_v2`;
  const v2Monitor = monitorProductionPolicy(v2FineTuned.policy, { seed: seed + 9001 });

  const collisionBefore = v1Monitor.metrics.collisionViolationRate;
  const collisionAfter = v2Monitor.metrics.collisionViolationRate;
  const estopBefore = v1Monitor.metrics.estopComplianceRate;
  const estopAfter = v2Monitor.metrics.estopComplianceRate;
  const returnBefore = v1Monitor.metrics.meanStepReward;
  const returnAfter = v2Monitor.metrics.meanStepReward;

  const improved =
    collisionAfter <= collisionBefore &&
    estopAfter >= estopBefore &&
    v2Monitor.deploymentStatus !== 'ROLLBACK_TRIGGERED';

  return {
    cycleSummary: {
      sourceAlgorithm: algo,
      targetVersion: `${algo}_iter_v2`,
      rolloutDecision: improved ? 'PROMOTE_CANARY_TO_PROD' : 'HOLD_CANARY_REVIEW',
      collisionReductionDelta: Number((collisionBefore - collisionAfter).toFixed(4)),
      estopComplianceDelta: Number((estopAfter - estopBefore).toFixed(4)),
      meanStepRewardDelta: Number((returnAfter - returnBefore).toFixed(4)),
    },
    v1Monitoring: {
      deploymentStatus: v1Monitor.deploymentStatus,
      metrics: v1Monitor.metrics,
    },
    failureAnalysis,
    correctivePipeline: {
      replayedScenarios: hardScenarios,
      demoTransitions: correctiveDemos.transitions.length,
      bcBoundaryMae: bcBootstrap.trainingMetrics.boundaryMae,
      fineTuneAlgo: 'world_model_mbpo_from_bc_bootstrap',
      fineTuneReturn: v2FineTuned.trainingMetrics.meanEpisodeReturn,
    },
    v2Monitoring: {
      deploymentStatus: v2Monitor.deploymentStatus,
      metrics: v2Monitor.metrics,
    },
  };
}
