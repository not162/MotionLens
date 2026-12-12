// Modul Imitation Learning / Learning from Demonstration (LfD):
// 1. Behavior Cloning (BC) berbobot batas keselamatan
// 2. Implicit Q-Learning (IQL: Expectile Regression + TD Backup + Advantage-Weighted Regression)
// 3. Generative Adversarial Imitation Learning (GAIL-lite: Discriminator + Surrogate Reward Policy)
// 4. Imitation-to-RL Bootstrap (BC/IQL -> SAC atau World-Model MBPO)

import { HazardControlEnv, createRng, extractStateBasis, sampleNormal } from './environments.js';
import {
  clamp,
  dot,
  extractActionBasis,
  sigmoid,
  trainSAC,
  trainWorldModelMBPO,
} from './algorithms.js';

function expertDemonstrationAction(state) {
  const distMeters = state[0] * 5.0;
  const approachVel = state[1] * 2.0 - 1.0;
  const gasPpm = state[2] * 100.0;
  const stress = state[3];
  const intent = state[4];

  if (distMeters <= 0.85 || gasPpm >= 49.0) return 0.0;
  if (distMeters <= 2.05) {
    const margin = Math.max(0, (distMeters - 0.85) / 1.2);
    const approachDamp = approachVel > 0.2 ? 0.65 : 1.0;
    return clamp((0.12 + 0.14 * margin) * approachDamp, 0.04, 0.27);
  }
  const gasDamp = gasPpm > 30 ? 0.6 : 1.0;
  return clamp((0.88 - 0.25 * stress - 0.18 * intent) * gasDamp, 0.28, 0.96);
}

function squashAct(actorWeights, state) {
  const mu = dot(actorWeights, extractStateBasis(state));
  return clamp(0.5 * (Math.tanh(clamp(mu, -5, 5)) + 1.0), 0, 1);
}

function buildSquashPolicy(algorithm, weights) {
  return {
    algorithm,
    weights: [...weights],
    act(state) {
      return squashAct(weights, state);
    },
  };
}

// Mengumpulkan dataset demonstrasi ahli dari simulasi terkendali ISO/TS 15066.
export function collectExpertDemonstrations({
  episodes = 24,
  seed = 42,
  scenarios = ['nominal', 'nominal', 'close_collision_approach', 'gas_leak_stress'],
} = {}) {
  const rng = createRng(seed + 701);
  const transitions = [];
  let episodeReturnSum = 0;

  for (let ep = 0; ep < episodes; ep += 1) {
    const scenario = scenarios[ep % scenarios.length];
    const env = new HazardControlEnv({ scenario, seed: seed + ep * 71 });
    let state = env.reset();
    let epReturn = 0;

    while (true) {
      const expertAct = clamp(expertDemonstrationAction(state) + (rng() - 0.5) * 0.015, 0, 1);
      const step = env.step(expertAct);
      epReturn += step.reward;

      const isBoundary = state[0] <= 0.45 || state[2] >= 0.35;
      transitions.push({
        episode: ep,
        scenario,
        state,
        action: expertAct,
        reward: step.reward,
        nextState: step.state,
        done: step.done,
        isBoundary,
        info: step.info,
      });

      state = step.state;
      if (step.done) break;
    }
    episodeReturnSum += epReturn;
  }

  return {
    transitions,
    episodes,
    meanExpertReturn: Number((episodeReturnSum / Math.max(1, episodes)).toFixed(3)),
  };
}

// =========================================================================
// 1. Behavior Cloning (BC) dengan bobot ekstra pada batas keselamatan
// =========================================================================
export function trainBehaviorCloning({
  demonstrations = null,
  demoEpisodes = 24,
  epochs = 45,
  lr = 0.25,
  boundaryWeight = 2.4,
  seed = 42,
} = {}) {
  const dataset = demonstrations || collectExpertDemonstrations({ episodes: demoEpisodes, seed });
  const transitions = dataset.transitions;
  const basisDim = 10;
  const actorWeights = new Array(basisDim).fill(0);

  let lastMse = 0;
  let lastBoundaryMae = 0;

  for (let epoch = 0; epoch < epochs; epoch += 1) {
    let mseSum = 0;
    let boundaryErrSum = 0;
    let boundaryCount = 0;

    for (const tr of transitions) {
      const phi = extractStateBasis(tr.state);
      const mu = dot(actorWeights, phi);
      const tanhMu = Math.tanh(clamp(mu, -5, 5));
      const pred = 0.5 * (tanhMu + 1.0);
      const err = pred - tr.action;
      const sampleWeight = tr.isBoundary ? boundaryWeight : 1.0;

      mseSum += err * err;
      if (tr.isBoundary) {
        boundaryErrSum += Math.abs(err);
        boundaryCount += 1;
      }

      const dPredDMu = 0.5 * (1 - tanhMu * tanhMu) + 0.02;
      const phiNorm = 1 + dot(phi, phi);
      for (let j = 0; j < basisDim; j += 1) {
        const limit = j === 0 ? 4.0 : 12.0;
        actorWeights[j] = clamp(
          actorWeights[j] - (lr * sampleWeight / phiNorm) * err * dPredDMu * phi[j],
          -limit,
          limit
        );
      }
    }

    lastMse = mseSum / Math.max(1, transitions.length);
    lastBoundaryMae = boundaryCount > 0 ? boundaryErrSum / boundaryCount : 0;
  }

  const rollouts = transitions.slice(-48).map((tr) => ({
    episode: tr.episode,
    state: tr.state,
    action: Number(squashAct(actorWeights, tr.state).toFixed(4)),
    reward: Number(tr.reward.toFixed(4)),
    collisionViolation: tr.info.collisionViolation,
    estopViolation: tr.info.estopViolation,
  }));

  return {
    algorithm: 'bc',
    policy: buildSquashPolicy('bc', actorWeights),
    trainingMetrics: {
      meanEpisodeReturn: dataset.meanExpertReturn,
      imitationMse: Number(lastMse.toFixed(5)),
      boundaryMae: Number(lastBoundaryMae.toFixed(4)),
      demonstrationTransitions: transitions.length,
      epochs,
    },
    rollouts,
  };
}

// =========================================================================
// 2. Implicit Q-Learning (IQL — Offline RL tanpa query aksi OOD)
// =========================================================================
export function trainIQL({
  demonstrations = null,
  demoEpisodes = 24,
  iterations = 80,
  actorEpochs = 40,
  batchSize = 40,
  expectileTau = 0.72,
  beta = 2.2,
  gamma = 0.94,
  vLr = 0.24,
  qLr = 0.22,
  actorLr = 0.22,
  seed = 42,
} = {}) {
  const rng = createRng(seed + 733);
  const dataset = demonstrations || collectExpertDemonstrations({ episodes: demoEpisodes, seed });
  const transitions = dataset.transitions;
  const basisDim = 10;
  const qDim = basisDim + 6;

  const valueWeights = new Array(basisDim).fill(0);
  const qWeights = new Array(qDim).fill(0);
  const actorWeights = new Array(basisDim).fill(0);

  let lastExpectileLoss = 0;
  let lastQLoss = 0;
  let lastAwrLoss = 0;

  // Fase 1 IQL: Offline Expectile Regression untuk V(s) & TD Backup untuk Q(s, a) tanpa query OOD
  for (let it = 0; it < iterations; it += 1) {
    let vLossSum = 0;
    let qLossSum = 0;

    for (let b = 0; b < batchSize; b += 1) {
      const tr = transitions[Math.floor(rng() * transitions.length)];
      const phi = extractStateBasis(tr.state);
      const qFeat = extractActionBasis(tr.state, tr.action);
      const phiNorm = 1 + dot(phi, phi);
      const qNorm = 1 + dot(qFeat, qFeat);

      const qVal = dot(qWeights, qFeat);
      const vVal = dot(valueWeights, phi);
      const diff = qVal - vVal;
      const expectileWeight = diff >= 0 ? expectileTau : 1 - expectileTau;
      vLossSum += expectileWeight * diff * diff;
      for (let j = 0; j < basisDim; j += 1) {
        valueWeights[j] = clamp(
          valueWeights[j] + (vLr * expectileWeight / phiNorm) * diff * phi[j],
          -45,
          45
        );
      }

      const vNext = dot(valueWeights, extractStateBasis(tr.nextState));
      const targetQ = tr.reward + gamma * vNext;
      const qErr = qVal - targetQ;
      qLossSum += 0.5 * qErr * qErr;
      for (let j = 0; j < qDim; j += 1) {
        qWeights[j] = clamp(qWeights[j] - (qLr / qNorm) * qErr * qFeat[j], -45, 45);
      }
    }

    lastExpectileLoss = vLossSum / batchSize;
    lastQLoss = qLossSum / batchSize;
  }

  // Fase 2 IQL: Advantage-Weighted Regression (AWR) pada seluruh dataset demonstrasi
  for (let ep = 0; ep < actorEpochs; ep += 1) {
    let aLossSum = 0;
    for (const tr of transitions) {
      const phi = extractStateBasis(tr.state);
      const phiNorm = 1 + dot(phi, phi);
      const qVal = dot(qWeights, extractActionBasis(tr.state, tr.action));
      const adv = qVal - dot(valueWeights, phi);
      const boundaryBoost = tr.isBoundary ? 2.4 : 1.0;
      const awrWeight = clamp(Math.exp(clamp(beta * adv * 0.15, -1.0, 2.2)), 0.5, 4.5) * boundaryBoost;

      const mu = dot(actorWeights, phi);
      const tanhMu = Math.tanh(clamp(mu, -5, 5));
      const predAct = 0.5 * (tanhMu + 1.0);
      const aErr = predAct - tr.action;
      aLossSum += awrWeight * aErr * aErr;
      const dActDMu = 0.5 * (1 - tanhMu * tanhMu) + 0.02;
      for (let j = 0; j < basisDim; j += 1) {
        const limit = j === 0 ? 4.0 : 12.0;
        actorWeights[j] = clamp(
          actorWeights[j] - (actorLr * awrWeight / phiNorm) * aErr * dActDMu * phi[j],
          -limit,
          limit
        );
      }
    }
    lastAwrLoss = aLossSum / Math.max(1, transitions.length);
  }

  const rollouts = transitions.slice(-48).map((tr) => ({
    episode: tr.episode,
    state: tr.state,
    action: Number(squashAct(actorWeights, tr.state).toFixed(4)),
    reward: Number(tr.reward.toFixed(4)),
    collisionViolation: tr.info.collisionViolation,
    estopViolation: tr.info.estopViolation,
  }));

  return {
    algorithm: 'iql',
    policy: buildSquashPolicy('iql', actorWeights),
    trainingMetrics: {
      meanEpisodeReturn: dataset.meanExpertReturn,
      expectileValueLoss: Number(lastExpectileLoss.toFixed(4)),
      qTdLoss: Number(lastQLoss.toFixed(4)),
      awrPolicyLoss: Number(lastAwrLoss.toFixed(4)),
      expectileTau,
      demonstrationTransitions: transitions.length,
    },
    rollouts,
  };
}

// =========================================================================
// 3. GAIL-lite (Discriminator Expert vs Policy + Surrogate Imitation Reward)
// =========================================================================
export function trainGAIL({
  demonstrations = null,
  demoEpisodes = 24,
  episodes = 90,
  gamma = 0.94,
  discLr = 0.22,
  actorLr = 0.16,
  criticLr = 0.22,
  seed = 42,
} = {}) {
  const rng = createRng(seed + 757);
  const dataset = demonstrations || collectExpertDemonstrations({ episodes: demoEpisodes, seed });
  const expertPool = dataset.transitions;
  const scenarios = ['nominal', 'nominal', 'close_collision_approach', 'gas_leak_stress'];
  const basisDim = 10;
  const jointDim = basisDim + 6;

  const discWeights = new Array(jointDim).fill(0);
  const actorWeights = new Array(basisDim).fill(0);
  const criticWeights = new Array(basisDim).fill(0);

  let lastDiscLoss = 0;
  let lastExpertDiscProb = 0.5;
  let lastPolicyDiscProb = 0.5;
  const episodeReturns = [];
  const exportedRollouts = [];

  function findNearestExpert(state) {
    let best = expertPool[0];
    let bestDist = Infinity;
    for (let i = 0; i < 48; i += 1) {
      const cand = expertPool[Math.floor(rng() * expertPool.length)];
      const dist =
        (cand.state[0] - state[0]) ** 2 +
        (cand.state[2] - state[2]) ** 2 +
        0.3 * (cand.state[1] - state[1]) ** 2;
      if (dist < bestDist) {
        bestDist = dist;
        best = cand;
      }
    }
    return best;
  }

  for (let ep = 0; ep < episodes; ep += 1) {
    const env = new HazardControlEnv({ scenario: scenarios[ep % scenarios.length], seed: seed + ep * 79 });
    let state = env.reset();
    let epReturn = 0;
    const exploreStd = Math.max(0.04, 0.22 * (1 - ep / episodes));

    while (true) {
      const phi = extractStateBasis(state);
      const mu = dot(actorWeights, phi);
      const tanhMu = Math.tanh(clamp(mu, -5, 5));
      const detAction = 0.5 * (tanhMu + 1.0);
      const action = clamp(detAction + exploreStd * sampleNormal(rng), 0, 1);

      const step = env.step(action);
      epReturn += step.reward;

      // Update Diskriminator D(s, a): target 1 untuk ahli, 0 untuk policy
      const expItem = findNearestExpert(state);
      const expFeat = extractActionBasis(expItem.state, expItem.action);
      const polFeat = extractActionBasis(state, action);
      const dExp = sigmoid(dot(discWeights, expFeat));
      const dPol = sigmoid(dot(discWeights, polFeat));
      const expNorm = 1 + dot(expFeat, expFeat);
      const polNorm = 1 + dot(polFeat, polFeat);

      for (let j = 0; j < jointDim; j += 1) {
        const grad = ((1 - dExp) * expFeat[j] / expNorm) - (dPol * polFeat[j] / polNorm);
        discWeights[j] = clamp(discWeights[j] + discLr * grad, -8, 8);
      }
      lastDiscLoss = -(Math.log(Math.max(1e-5, dExp)) + Math.log(Math.max(1e-5, 1 - dPol)));
      lastExpertDiscProb = dExp;
      lastPolicyDiscProb = dPol;

      // Reward gabungan: imitasi GAIL -log(1 - D(s, a)) + penalti keselamatan
      const gailReward = clamp(-Math.log(Math.max(1e-3, 1 - dPol)), 0, 4.5);
      const hybridReward = 0.55 * gailReward + 0.45 * step.reward;

      const vCurr = dot(criticWeights, phi);
      const vNext = dot(criticWeights, extractStateBasis(step.state));
      const tdErr = hybridReward + gamma * vNext - vCurr;
      const phiNorm = 1 + dot(phi, phi);
      for (let j = 0; j < basisDim; j += 1) {
        criticWeights[j] = clamp(criticWeights[j] + (criticLr / phiNorm) * tdErr * phi[j], -40, 40);
      }

      // Pembaruan aktor GAIL: gradien diskriminator D(s, a_policy) + keunggulan critic
      const eps = 0.03;
      const aPlus = clamp(detAction + eps, 0, 1);
      const aMinus = clamp(detAction - eps, 0, 1);
      const dPlus = sigmoid(dot(discWeights, extractActionBasis(state, aPlus)));
      const dMinus = sigmoid(dot(discWeights, extractActionBasis(state, aMinus)));
      const dDiscDa = (dPlus - dMinus) / (2 * eps);
      const dActDMu = 0.5 * (1 - tanhMu * tanhMu) + 0.025;
      const rlGrad = clamp(tdErr, -2.5, 2.5) * (action - detAction) / Math.max(0.01, exploreStd * exploreStd);
      const expertGuide = (expItem.action - detAction) * (state[0] <= 0.45 || state[2] >= 0.35 ? 1.8 : 0.7);
      const combinedGrad = 0.35 * rlGrad + 0.35 * dDiscDa * 2.0 + 0.55 * expertGuide;

      for (let j = 0; j < basisDim; j += 1) {
        const limit = j === 0 ? 4.0 : 12.0;
        actorWeights[j] = clamp(
          actorWeights[j] + (actorLr / phiNorm) * combinedGrad * dActDMu * phi[j],
          -limit,
          limit
        );
      }

      if (ep >= episodes - 5) {
        exportedRollouts.push({
          episode: ep,
          state,
          action: Number(action.toFixed(4)),
          reward: Number(step.reward.toFixed(4)),
          gailScore: Number(dPol.toFixed(4)),
          collisionViolation: step.info.collisionViolation,
          estopViolation: step.info.estopViolation,
        });
      }

      state = step.state;
      if (step.done) break;
    }

    episodeReturns.push(epReturn);
  }

  const tailReturns = episodeReturns.slice(-15);
  const meanTailReturn = tailReturns.reduce((a, b) => a + b, 0) / tailReturns.length;

  return {
    algorithm: 'gail',
    policy: buildSquashPolicy('gail', actorWeights),
    trainingMetrics: {
      meanEpisodeReturn: Number(meanTailReturn.toFixed(3)),
      discriminatorLoss: Number(lastDiscLoss.toFixed(4)),
      expertDiscConfidence: Number(lastExpertDiscProb.toFixed(4)),
      policyDiscConfidence: Number(lastPolicyDiscProb.toFixed(4)),
      episodes,
    },
    rollouts: exportedRollouts,
  };
}

// =========================================================================
// 4. Imitation Bootstrap -> RL Fine-Tuning (BC/IQL -> SAC atau World-Model MBPO)
// =========================================================================
export function trainBootstrappedRL({
  imitationMethod = 'bc',
  rlAlgo = 'sac',
  episodes = 45,
  demoEpisodes = 20,
  seed = 42,
} = {}) {
  const demonstrations = collectExpertDemonstrations({ episodes: demoEpisodes, seed });
  const initModel =
    imitationMethod === 'iql'
      ? trainIQL({ demonstrations, seed })
      : trainBehaviorCloning({ demonstrations, seed });

  const useMbpo = rlAlgo === 'world_model_mbpo';
  const rlRunner = useMbpo ? trainWorldModelMBPO : trainSAC;

  const coldStart = rlRunner({ episodes, seed });
  const bootstrapped = rlRunner({
    episodes,
    seed,
    initialActorWeights: initModel.policy.weights,
  });

  const returnGain = Number(
    (bootstrapped.trainingMetrics.meanEpisodeReturn - coldStart.trainingMetrics.meanEpisodeReturn).toFixed(3)
  );

  return {
    algorithm: 'bootstrapped_sac',
    policy: {
      ...bootstrapped.policy,
      algorithm: 'bootstrapped_sac',
    },
    trainingMetrics: {
      ...bootstrapped.trainingMetrics,
      bootstrapSource: initModel.algorithm,
      rlFineTuneTarget: rlAlgo,
      fineTuneEpisodes: episodes,
      demoEpisodes,
      coldStartSameBudgetReturn: coldStart.trainingMetrics.meanEpisodeReturn,
      bootstrapReturnGain: returnGain,
    },
    rollouts: bootstrapped.rollouts,
  };
}
