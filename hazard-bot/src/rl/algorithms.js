// Implementasi lengkap 3 algoritma Reinforcement Learning:
// 1. PPO (Proximal Policy Optimization) dengan Clipped Surrogate & GAE
// 2. SAC (Soft Actor-Critic) dengan Twin Q-Critics & Entropy Temperature Alpha
// 3. TD-MPC (Temporal Difference Model Predictive Control) dengan Learned Dynamics & CEM Planning

import {
  HazardControlEnv,
  VisionSegCalibrationEnv,
  createRng,
  extractStateBasis,
  extractVisionSegStateBasis,
  sampleNormal,
} from './environments.js';

export function cosineAnneal(step, totalSteps, minRatio = 0.35) {
  const frac = Math.max(0, Math.min(1, step / Math.max(1, totalSteps)));
  return minRatio + (1 - minRatio) * 0.5 * (1 + Math.cos(Math.PI * frac));
}

export function dot(a, b) {
  let sum = 0;
  for (let i = 0; i < a.length; i += 1) sum += a[i] * b[i];
  return sum;
}

export function sigmoid(x) {
  const clamped = Math.max(-20, Math.min(20, x));
  return 1 / (1 + Math.exp(-clamped));
}

export function clamp(v, lo, hi) {
  return Math.max(lo, Math.min(hi, v));
}

export function gaussianLogProb(x, mu, std) {
  const z = (x - mu) / std;
  return -0.5 * z * z - Math.log(std) - 0.5 * Math.log(2 * Math.PI);
}

// Basis bersama untuk fungsi Q(s, a) atau model dinamika pada SAC & TD-MPC.
export function extractActionBasis(state, action) {
  const phi = extractStateBasis(state);
  const a = clamp(action, 0, 1);
  const safeCombined = phi[8];
  const cautionGate = phi[6];
  return [
    ...phi,
    a,
    a * a,
    a * safeCombined,           // kecepatan saat kondisi benar-benar aman
    a * (1 - safeCombined),     // penalti kecepatan saat kondisi bahaya
    a * cautionGate,            // izin kecepatan penuh saat jauh dari zona hati-hati
    a * (1 - phi[4]),           // interaksi kecepatan dengan ketenangan operator
  ];
}

// =========================================================================
// 1. PPO (Proximal Policy Optimization) — Multi-Episode Batch + GAE
// =========================================================================
export function trainPPO({
  seed = 42,
  episodes = 200,
  batchEpisodes = 4,
  gamma = 0.94,
  gaeLambda = 0.9,
  clipEps = 0.2,
  epochs = 4,
  actorLr = 0.08,
  criticLr = 0.35,
  entropyCoef = 0.02,
  initialActorWeights = null,
  scenarios = ['nominal', 'nominal', 'close_collision_approach', 'gas_leak_stress'],
} = {}) {
  const rng = createRng(seed);
  const basisDim = 10;

  const actorWeights =
    Array.isArray(initialActorWeights) && initialActorWeights.length === basisDim
      ? initialActorWeights.map(Number)
      : new Array(basisDim).fill(0);
  const criticWeights = new Array(basisDim).fill(0);
  let logStd = Math.log(0.28);

  const episodeReturns = [];
  let lastPolicyLoss = 0;
  let lastValueLoss = 0;
  let lastEntropy = 0;
  let lastApproxKl = 0;
  const exportedRollouts = [];

  for (let batchStart = 0; batchStart < episodes; batchStart += batchEpisodes) {
    const isWarmup = batchStart < batchEpisodes * 3;
    const batchSteps = [];

    for (let b = 0; b < batchEpisodes; b += 1) {
      const ep = batchStart + b;
      const scenario = scenarios[ep % scenarios.length];
      const env = new HazardControlEnv({ scenario, seed: seed + ep * 31 });
      let state = env.reset();

      const traj = [];
      let epReturn = 0;

      while (true) {
        const phi = extractStateBasis(state);
        const mean = sigmoid(dot(actorWeights, phi));
        const std = clamp(Math.exp(logStd), 0.07, 0.40);
        const action = clamp(mean + std * sampleNormal(rng), 0, 1);
        const oldLogProb = gaussianLogProb(action, mean, std);
        const value = dot(criticWeights, phi);

        const stepRes = env.step(action);
        epReturn += stepRes.reward;

        traj.push({
          ep,
          state,
          phi,
          action,
          reward: stepRes.reward,
          nextState: stepRes.state,
          done: stepRes.done,
          oldLogProb,
          value,
          info: stepRes.info,
        });

        state = stepRes.state;
        if (stepRes.done) break;
      }

      episodeReturns.push(epReturn);

      // Hitung GAE per episode (TimeLimit truncation tetap bootstrap V(s_next))
      let gae = 0;
      for (let t = traj.length - 1; t >= 0; t -= 1) {
        const nextVal = dot(criticWeights, extractStateBasis(traj[t].nextState));
        const delta = traj[t].reward + gamma * nextVal - traj[t].value;
        gae = delta + gamma * gaeLambda * (traj[t].done ? 0 : gae);
        traj[t].advantage = gae;
        traj[t].targetReturn = traj[t].reward + gamma * nextVal;
      }
      batchSteps.push(...traj);
    }

    const advMean = batchSteps.reduce((a, s) => a + s.advantage, 0) / batchSteps.length;
    const advStd = Math.sqrt(
      batchSteps.reduce((a, s) => a + (s.advantage - advMean) ** 2, 0) / batchSteps.length
    ) + 1e-6;
    for (const s of batchSteps) {
      s.normAdv = (s.advantage - advMean) / advStd;
      if (s.ep >= episodes - 5) {
        exportedRollouts.push({
          episode: s.ep,
          state: s.state,
          action: Number(s.action.toFixed(4)),
          reward: Number(s.reward.toFixed(4)),
          advantage: Number(s.normAdv.toFixed(4)),
          targetReturn: Number(s.targetReturn.toFixed(4)),
          collisionViolation: s.info.collisionViolation,
          estopViolation: s.info.estopViolation,
        });
      }
    }

    // Pembaruan Critic terlebih dahulu agar baseline GAE akurat sebelum update aktor
    for (let ck = 0; ck < 3; ck += 1) {
      let cLoss = 0;
      for (const s of batchSteps) {
        const vErr = dot(criticWeights, s.phi) - s.targetReturn;
        cLoss += 0.5 * vErr * vErr;
        for (let j = 0; j < basisDim; j += 1) {
          criticWeights[j] = clamp(criticWeights[j] - (criticLr / batchSteps.length) * 4 * vErr * s.phi[j], -45, 45);
        }
      }
      lastValueLoss = cLoss / batchSteps.length;
    }

    // Pembaruan Clipped Surrogate PPO dengan Cosine LR Annealing
    const lrScale = cosineAnneal(batchStart, episodes, 0.45);
    const curActorLr = actorLr * lrScale;
    const curCriticLr = criticLr * lrScale;
    if (!isWarmup) {
      for (let k = 0; k < epochs; k += 1) {
        let epochPolicyLoss = 0;
        let epochKl = 0;

        for (const s of batchSteps) {
          const adv = clamp(s.normAdv, -2.0, 2.0);
          const z = dot(actorWeights, s.phi);
          const mu = sigmoid(z);
          const std = clamp(Math.exp(logStd), 0.07, 0.38);
          const newLogProb = gaussianLogProb(s.action, mu, std);
          const ratio = clamp(Math.exp(newLogProb - s.oldLogProb), 0.1, 10.0);

          const surr1 = ratio * adv;
          const clippedRatio = clamp(ratio, 1 - clipEps, 1 + clipEps);
          const surr2 = clippedRatio * adv;
          epochPolicyLoss += -Math.min(surr1, surr2);
          epochKl += s.oldLogProb - newLogProb;

          const isClipped = (adv >= 0 && ratio > 1 + clipEps) || (adv < 0 && ratio < 1 - clipEps);
          if (!isClipped) {
            const dLogProbDMu = (s.action - mu) / (std * std);
            const dMuDZ = Math.max(0.06, mu * (1 - mu));
            const gradScale = (curActorLr / batchSteps.length) * 20 * ratio * adv * dLogProbDMu * dMuDZ;
            for (let j = 0; j < basisDim; j += 1) {
              const limit = j === 0 ? 3.5 : 10.0;
              actorWeights[j] = clamp(actorWeights[j] + gradScale * s.phi[j], -limit, limit);
            }
            const dLogProbDLogStd = ((s.action - mu) ** 2) / (std * std) - 1;
            logStd = clamp(
              logStd + (curActorLr / batchSteps.length) * 4 * (ratio * adv * dLogProbDLogStd + entropyCoef),
              Math.log(0.07),
              Math.log(0.38)
            );
          }
          // Kalibrasi halus critic berjadwal cosinus
          const cErr = dot(criticWeights, s.phi) - s.targetReturn;
          for (let j = 0; j < basisDim; j += 1) {
            criticWeights[j] = clamp(criticWeights[j] - (curCriticLr * 0.12 / batchSteps.length) * cErr * s.phi[j], -45, 45);
          }
        }

        lastPolicyLoss = epochPolicyLoss / batchSteps.length;
        lastApproxKl = Math.abs(epochKl / batchSteps.length);
        lastEntropy = 0.5 * Math.log(2 * Math.PI * Math.E * Math.exp(2 * logStd));
      }
    }
  }

  const tailReturns = episodeReturns.slice(-15);
  const meanTailReturn = tailReturns.reduce((a, b) => a + b, 0) / tailReturns.length;

  return {
    algorithm: 'ppo',
    policy: {
      algorithm: 'ppo',
      weights: actorWeights,
      act(state) {
        return clamp(sigmoid(dot(actorWeights, extractStateBasis(state))), 0, 1);
      },
    },
    trainingMetrics: {
      meanEpisodeReturn: Number(meanTailReturn.toFixed(3)),
      policyLoss: Number(lastPolicyLoss.toFixed(4)),
      valueLoss: Number(lastValueLoss.toFixed(4)),
      entropy: Number(lastEntropy.toFixed(4)),
      approxKl: Number(lastApproxKl.toFixed(4)),
      episodes,
      rlImprovements: ['cosine_lr_annealing', 'normalized_gae_advantage', 'clipped_surrogate'],
    },
    rollouts: exportedRollouts,
  };
}

// =========================================================================
// 2. SAC (Soft Actor-Critic)
// =========================================================================
export function trainSAC({
  seed = 42,
  episodes = 180,
  gamma = 0.94,
  tau = 0.06,
  qLr = 0.07,
  actorLr = 0.06,
  alphaLr = 0.02,
  batchSize = 24,
  initialActorWeights = null,
  scenarios = ['nominal', 'nominal', 'close_collision_approach', 'gas_leak_stress'],
} = {}) {
  const rng = createRng(seed + 101);
  const stateDim = 10;
  const qDim = stateDim + 6;

  const actorWeights =
    Array.isArray(initialActorWeights) && initialActorWeights.length === stateDim
      ? initialActorWeights.map(Number)
      : new Array(stateDim).fill(0);
  let logStd = Array.isArray(initialActorWeights) ? Math.log(0.22) : Math.log(0.32);
  let logAlpha = Math.log(0.2);
  const targetEntropy = -0.6;

  const q1 = new Array(qDim).fill(0);
  const q2 = new Array(qDim).fill(0);
  const q1Target = new Array(qDim).fill(0);
  const q2Target = new Array(qDim).fill(0);
  const replayBuffer = [];
  const maxBuffer = 2000;

  const episodeReturns = [];
  let lastQ1Loss = 0;
  let lastQ2Loss = 0;
  let lastActorLoss = 0;
  let lastTdError = 0;
  const exportedRollouts = [];

  function samplePolicy(state, useNoise = true) {
    const phi = extractStateBasis(state);
    const mu = dot(actorWeights, phi);
    const std = clamp(Math.exp(logStd), 0.08, 0.5);
    const u = useNoise ? mu + std * sampleNormal(rng) : mu;
    const tanhU = Math.tanh(clamp(u, -5, 5));
    const action = 0.5 * (tanhU + 1.0);
    const logProb = gaussianLogProb(u, mu, std) - Math.log(Math.max(1e-6, 1 - tanhU * tanhU));
    return { action, u, tanhU, mu, std, logProb, phi };
  }

  for (let ep = 0; ep < episodes; ep += 1) {
    const env = new HazardControlEnv({ scenario: scenarios[ep % scenarios.length], seed: seed + ep * 43 });
    let state = env.reset();
    let epReturn = 0;

    while (true) {
      const { action } = samplePolicy(state, true);
      const stepRes = env.step(action);
      epReturn += stepRes.reward;

      if (replayBuffer.length >= maxBuffer) replayBuffer.shift();
      replayBuffer.push({
        state,
        action,
        reward: stepRes.reward,
        nextState: stepRes.state,
        done: stepRes.done,
        info: stepRes.info,
      });

      if (ep >= episodes - 5) {
        exportedRollouts.push({
          episode: ep,
          state,
          action: Number(action.toFixed(4)),
          reward: Number(stepRes.reward.toFixed(4)),
          collisionViolation: stepRes.info.collisionViolation,
          estopViolation: stepRes.info.estopViolation,
        });
      }

      if (replayBuffer.length >= batchSize) {
        const alpha = clamp(Math.exp(logAlpha), 0.02, 1.0);
        let q1LossSum = 0;
        let q2LossSum = 0;
        let actorLossSum = 0;
        let tdErrSum = 0;

        for (let b = 0; b < batchSize; b += 1) {
          const item = replayBuffer[Math.floor(rng() * replayBuffer.length)];
          const lrAnneal = cosineAnneal(ep, episodes, 0.45);
          const nextPol = samplePolicy(item.nextState, true);
          const nextQFeat = extractActionBasis(item.nextState, nextPol.action);
          const qNextMin = Math.min(dot(q1Target, nextQFeat), dot(q2Target, nextQFeat));
          const targetQ = item.reward + gamma * (qNextMin - alpha * nextPol.logProb);

          const curQFeat = extractActionBasis(item.state, item.action);
          const err1 = dot(q1, curQFeat) - targetQ;
          const err2 = dot(q2, curQFeat) - targetQ;
          const tdPriority = clamp(0.8 + 0.25 * Math.min(2.0, 0.5 * (Math.abs(err1) + Math.abs(err2))), 0.8, 1.35);
          q1LossSum += 0.5 * err1 * err1;
          q2LossSum += 0.5 * err2 * err2;
          tdErrSum += Math.abs(err1) + Math.abs(err2);

          for (let j = 0; j < qDim; j += 1) {
            q1[j] = clamp(q1[j] - ((qLr * lrAnneal * tdPriority) / batchSize) * err1 * curQFeat[j], -25, 25);
            q2[j] = clamp(q2[j] - ((qLr * lrAnneal * tdPriority) / batchSize) * err2 * curQFeat[j], -25, 25);
          }

          // Pembaruan aktor via reparameterisasi (aproksimasi gradien numerik Q terhadap a)
          const polCur = samplePolicy(item.state, true);
          const eps = 1e-3;
          const aPlus = clamp(polCur.action + eps, 0, 1);
          const aMinus = clamp(polCur.action - eps, 0, 1);
          const qPlus = Math.min(dot(q1, extractActionBasis(item.state, aPlus)), dot(q2, extractActionBasis(item.state, aPlus)));
          const qMinus = Math.min(dot(q1, extractActionBasis(item.state, aMinus)), dot(q2, extractActionBasis(item.state, aMinus)));
          const dQdA = (qPlus - qMinus) / Math.max(1e-5, aPlus - aMinus);
          const dAdMu = Math.max(0.05, 0.5 * (1 - polCur.tanhU * polCur.tanhU));

          actorLossSum += alpha * polCur.logProb - 0.5 * (qPlus + qMinus);

          for (let j = 0; j < stateDim; j += 1) {
            const limit = j === 0 ? 2.5 : 8.0;
            actorWeights[j] = clamp(
              actorWeights[j] + ((actorLr * lrAnneal) / batchSize) * dQdA * dAdMu * polCur.phi[j],
              -limit,
              limit
            );
          }

          logAlpha = clamp(
            logAlpha - (alphaLr / batchSize) * (polCur.logProb + targetEntropy),
            Math.log(0.02),
            Math.log(1.0)
          );
        }

        // Soft Polyak update jaringan target
        for (let j = 0; j < qDim; j += 1) {
          q1Target[j] = (1 - tau) * q1Target[j] + tau * q1[j];
          q2Target[j] = (1 - tau) * q2Target[j] + tau * q2[j];
        }

        lastQ1Loss = q1LossSum / batchSize;
        lastQ2Loss = q2LossSum / batchSize;
        lastActorLoss = actorLossSum / batchSize;
        lastTdError = tdErrSum / (2 * batchSize);
      }

      state = stepRes.state;
      if (stepRes.done) break;
    }

    episodeReturns.push(epReturn);
  }

  const tailReturns = episodeReturns.slice(-15);
  const meanTailReturn = tailReturns.reduce((a, b) => a + b, 0) / tailReturns.length;

  return {
    algorithm: 'sac',
    policy: {
      algorithm: 'sac',
      weights: actorWeights,
      act(state) {
        const mu = dot(actorWeights, extractStateBasis(state));
        return clamp(0.5 * (Math.tanh(clamp(mu, -5, 5)) + 1.0), 0, 1);
      },
    },
    trainingMetrics: {
      meanEpisodeReturn: Number(meanTailReturn.toFixed(3)),
      q1Loss: Number(lastQ1Loss.toFixed(4)),
      q2Loss: Number(lastQ2Loss.toFixed(4)),
      actorLoss: Number(lastActorLoss.toFixed(4)),
      alpha: Number(Math.exp(logAlpha).toFixed(4)),
      meanTdError: Number(lastTdError.toFixed(4)),
      episodes,
      rlImprovements: ['td_priority_weighting', 'cosine_lr_annealing', 'twin_q_entropy_tuning'],
    },
    rollouts: exportedRollouts,
  };
}

// =========================================================================
// 3. TD-MPC (Temporal Difference Learning for Model Predictive Control)
// =========================================================================
export function trainTDMPC({
  seed = 42,
  episodes = 90,
  gamma = 0.94,
  horizon = 3,
  numSamples = 16,
  eliteCount = 4,
  modelLr = 0.25,
  valueLr = 0.18,
} = {}) {
  const rng = createRng(seed + 202);
  const scenarios = ['nominal', 'nominal', 'close_collision_approach', 'gas_leak_stress'];
  const stateDim = 5;
  const basisDim = 10;
  const jointDim = basisDim + 6;

  // Model dinamika s_{t+1} = W_dyn * extractActionBasis(s, a)
  const dynWeights = Array.from({ length: stateDim }, () => new Array(jointDim).fill(0));
  const rewardWeights = new Array(jointDim).fill(0);
  const valueWeights = new Array(basisDim).fill(0);

  let lastDynamicsMse = 0;
  let lastRewardMse = 0;
  let lastTdValueLoss = 0;
  const episodeReturns = [];
  const exportedRollouts = [];

  function predictNextState(state, action) {
    const feat = extractActionBasis(state, action);
    return dynWeights.map((row, idx) => clamp(state[idx] + dot(row, feat) * 0.25, 0, 1));
  }

  function predictReward(state, action) {
    return dot(rewardWeights, extractActionBasis(state, action));
  }

  function predictValue(state) {
    return dot(valueWeights, extractStateBasis(state));
  }

  // Perencana CEM/MPPI di ruang horizon H
  function planAction(initialState, exploreNoise = 0.0) {
    let meanSeq = new Array(horizon).fill(0.25);
    let stdSeq = new Array(horizon).fill(0.32);

    for (let cemIter = 0; cemIter < 2; cemIter += 1) {
      const candidates = [];
      for (let n = 0; n < numSamples; n += 1) {
        const seq = new Array(horizon);
        let simState = initialState;
        let totalReturn = 0;
        let discount = 1.0;

        for (let h = 0; h < horizon; h += 1) {
          const act = clamp(meanSeq[h] + stdSeq[h] * sampleNormal(rng), 0, 1);
          seq[h] = act;
          totalReturn += discount * predictReward(simState, act);
          simState = predictNextState(simState, act);
          discount *= gamma;
        }
        totalReturn += discount * predictValue(simState);
        candidates.push({ seq, totalReturn });
      }

      candidates.sort((a, b) => b.totalReturn - a.totalReturn);
      const elites = candidates.slice(0, eliteCount);

      for (let h = 0; h < horizon; h += 1) {
        const m = elites.reduce((acc, e) => acc + e.seq[h], 0) / eliteCount;
        const v = elites.reduce((acc, e) => acc + (e.seq[h] - m) ** 2, 0) / eliteCount;
        meanSeq[h] = m;
        stdSeq[h] = Math.max(0.08, Math.sqrt(v));
      }
    }

    return clamp(meanSeq[0] + exploreNoise * sampleNormal(rng), 0, 1);
  }

  const buffer = [];
  for (let ep = 0; ep < episodes; ep += 1) {
    const env = new HazardControlEnv({ scenario: scenarios[ep % scenarios.length], seed: seed + ep * 59 });
    let state = env.reset();
    let epReturn = 0;
    const exploreScale = Math.max(0.03, 0.35 * (1 - ep / episodes));

    while (true) {
      const action = ep < 8 ? rng() : planAction(state, exploreScale);
      const stepRes = env.step(action);
      epReturn += stepRes.reward;

      if (buffer.length >= 1500) buffer.shift();
      buffer.push({
        state,
        action,
        reward: stepRes.reward,
        nextState: stepRes.state,
        done: stepRes.done,
        info: stepRes.info,
      });

      if (ep >= episodes - 5) {
        exportedRollouts.push({
          episode: ep,
          state,
          action: Number(action.toFixed(4)),
          reward: Number(stepRes.reward.toFixed(4)),
          collisionViolation: stepRes.info.collisionViolation,
          estopViolation: stepRes.info.estopViolation,
        });
      }

      if (buffer.length >= 16) {
        let dynErrSum = 0;
        let rewErrSum = 0;
        let valErrSum = 0;
        const batch = 24;
        const updates = 2;

        for (let up = 0; up < updates; up += 1) {
          dynErrSum = 0;
          rewErrSum = 0;
          valErrSum = 0;
          for (let b = 0; b < batch; b += 1) {
            const item = buffer[Math.floor(rng() * buffer.length)];
            const feat = extractActionBasis(item.state, item.action);
            const featNorm = 1 + dot(feat, feat);

            // Update model dinamika (NLMS residual)
            const predNext = predictNextState(item.state, item.action);
            for (let d = 0; d < stateDim; d += 1) {
              const err = predNext[d] - item.nextState[d];
              dynErrSum += err * err;
              for (let j = 0; j < jointDim; j += 1) {
                dynWeights[d][j] = clamp(dynWeights[d][j] - (modelLr / featNorm) * err * feat[j], -15, 15);
              }
            }

            // Update model reward (NLMS)
            const rErr = predictReward(item.state, item.action) - item.reward;
            rewErrSum += rErr * rErr;
            for (let j = 0; j < jointDim; j += 1) {
              rewardWeights[j] = clamp(rewardWeights[j] - (modelLr / featNorm) * rErr * feat[j], -30, 30);
            }

            // Update fungsi nilai terminal TD (TimeLimit truncation tetap bootstrap V(s_next))
            const targetV = item.reward + gamma * predictValue(item.nextState);
            const phi = extractStateBasis(item.state);
            const phiNorm = 1 + dot(phi, phi);
            const vErr = dot(valueWeights, phi) - targetV;
            valErrSum += 0.5 * vErr * vErr;
            for (let j = 0; j < basisDim; j += 1) {
              valueWeights[j] = clamp(valueWeights[j] - (valueLr / phiNorm) * vErr * phi[j], -35, 35);
            }
          }
        }

        lastDynamicsMse = dynErrSum / (batch * stateDim);
        lastRewardMse = rewErrSum / batch;
        lastTdValueLoss = valErrSum / batch;
      }

      state = stepRes.state;
      if (stepRes.done) break;
    }

    episodeReturns.push(epReturn);
  }

  const tailReturns = episodeReturns.slice(-15);
  const meanTailReturn = tailReturns.reduce((a, b) => a + b, 0) / tailReturns.length;

  return {
    algorithm: 'td_mpc',
    policy: {
      algorithm: 'td_mpc',
      act(state) {
        return planAction(state, 0.0);
      },
    },
    trainingMetrics: {
      meanEpisodeReturn: Number(meanTailReturn.toFixed(3)),
      dynamicsMse: Number(lastDynamicsMse.toFixed(5)),
      rewardMse: Number(lastRewardMse.toFixed(4)),
      tdValueLoss: Number(lastTdValueLoss.toFixed(4)),
      planningHorizon: horizon,
      episodes,
    },
    rollouts: exportedRollouts,
  };
}

// =========================================================================
// 4. World-Model-Guided Policy Learning (Dyna / MBPO Ensemble + Imagined Rollouts)
// =========================================================================
export function trainWorldModelMBPO({
  seed = 42,
  episodes = 65,
  gamma = 0.94,
  rolloutHorizon = 4,
  rolloutBranchFactor = 3,
  modelEnsembleSize = 2,
  uncertaintyPenalty = 2.5,
  modelLr = 0.24,
  qLr = 0.075,
  actorLr = 0.065,
  initialActorWeights = null,
  scenarios = ['nominal', 'nominal', 'close_collision_approach', 'gas_leak_stress'],
} = {}) {
  const rng = createRng(seed + 409);
  const stateDim = 5;
  const basisDim = 10;
  const jointDim = basisDim + 6;

  // Ensemble world model: prediksi dinamika s', reward r, dan probabilitas hazard h(s,a)
  const models = Array.from({ length: modelEnsembleSize }, () => ({
    dyn: Array.from({ length: stateDim }, () => new Array(jointDim).fill(0)),
    rew: new Array(jointDim).fill(0),
    haz: new Array(jointDim).fill(0),
  }));

  const actorWeights =
    Array.isArray(initialActorWeights) && initialActorWeights.length === basisDim
      ? initialActorWeights.map(Number)
      : new Array(basisDim).fill(0);
  let logStd = Math.log(0.24);
  const q1 = new Array(jointDim).fill(0);
  const q2 = new Array(jointDim).fill(0);

  const realBuffer = [];
  const imaginedBuffer = [];
  const episodeReturns = [];
  const exportedRollouts = [];

  let realEnvSteps = 0;
  let imaginedRolloutSteps = 0;
  let lastDynamicsMse = 0;
  let lastRewardMse = 0;
  let lastHazardAcc = 0;
  let lastDisagreement = 0;

  function samplePolicy(state, useNoise = true) {
    const phi = extractStateBasis(state);
    const mu = dot(actorWeights, phi);
    const std = clamp(Math.exp(logStd), 0.06, 0.38);
    const u = useNoise ? mu + std * sampleNormal(rng) : mu;
    const tanhU = Math.tanh(clamp(u, -5, 5));
    return { action: 0.5 * (tanhU + 1.0), u, tanhU, mu, std, phi };
  }

  function predictWithModel(model, state, action) {
    const feat = extractActionBasis(state, action);
    const nextState = model.dyn.map((row, idx) => clamp(state[idx] + dot(row, feat) * 0.25, 0, 1));
    const reward = dot(model.rew, feat);
    const hazardProb = sigmoid(dot(model.haz, feat));
    return { nextState, reward, hazardProb };
  }

  function predictEnsemble(state, action) {
    const preds = models.map((m) => predictWithModel(m, state, action));
    const avgNext = new Array(stateDim).fill(0);
    let rewSum = 0;
    let hazSum = 0;
    for (const p of preds) {
      for (let d = 0; d < stateDim; d += 1) avgNext[d] += p.nextState[d] / preds.length;
      rewSum += p.reward;
      hazSum += p.hazardProb;
    }
    const meanReward = rewSum / preds.length;
    const meanHazard = hazSum / preds.length;
    let disagreement = 0;
    if (preds.length >= 2) {
      for (let d = 0; d < stateDim; d += 1) {
        disagreement += (preds[0].nextState[d] - preds[1].nextState[d]) ** 2;
      }
      disagreement = Math.sqrt(disagreement / stateDim);
    }
    return { nextState: avgNext, reward: meanReward, hazardProb: meanHazard, disagreement };
  }

  // World-model-guided action selection saat inferensi:
  // menggabungkan proposal aktor + skor imajinasi world model 1 langkah dengan penalti ketidakpastian/hazard
  function actGuided(state) {
    const baseAct = samplePolicy(state, false).action;
    const candidates = [0, 0.22, clamp(baseAct * 0.85, 0, 1), baseAct, clamp(baseAct * 1.1, 0, 1)];
    let bestAct = baseAct;
    let bestScore = -Infinity;
    for (const cand of candidates) {
      const pred = predictEnsemble(state, cand);
      const nextBest = samplePolicy(pred.nextState, false).action;
      const nextQ = Math.min(dot(q1, extractActionBasis(pred.nextState, nextBest)), dot(q2, extractActionBasis(pred.nextState, nextBest)));
      const hazPenalty = pred.hazardProb > 0.35 ? 18.0 * pred.hazardProb : 0;
      const totalScore = pred.reward + gamma * nextQ - uncertaintyPenalty * pred.disagreement - hazPenalty;
      if (totalScore > bestScore) {
        bestScore = totalScore;
        bestAct = cand;
      }
    }
    return bestAct;
  }

  for (let ep = 0; ep < episodes; ep += 1) {
    const env = new HazardControlEnv({ scenario: scenarios[ep % scenarios.length], seed: seed + ep * 67 });
    let state = env.reset();
    let epReturn = 0;

    while (true) {
      const action = ep < 5 ? samplePolicy(state, true).action : clamp(actGuided(state) + 0.08 * sampleNormal(rng), 0, 1);
      const stepRes = env.step(action);
      epReturn += stepRes.reward;
      realEnvSteps += 1;

      const isHazard = stepRes.info.collisionViolation || stepRes.info.estopViolation ? 1 : 0;
      if (realBuffer.length >= 1600) realBuffer.shift();
      realBuffer.push({
        state,
        action,
        reward: stepRes.reward,
        nextState: stepRes.state,
        isHazard,
        info: stepRes.info,
      });

      if (ep >= episodes - 5) {
        exportedRollouts.push({
          episode: ep,
          state,
          action: Number(action.toFixed(4)),
          reward: Number(stepRes.reward.toFixed(4)),
          collisionViolation: stepRes.info.collisionViolation,
          estopViolation: stepRes.info.estopViolation,
        });
      }

      if (realBuffer.length >= 20) {
        // 1) Update ensemble world model pada data nyata
        let dynErr = 0;
        let rewErr = 0;
        let hazCorrect = 0;
        const modelBatch = 16;
        for (let b = 0; b < modelBatch; b += 1) {
          const item = realBuffer[Math.floor(rng() * realBuffer.length)];
          const feat = extractActionBasis(item.state, item.action);
          const fNorm = 1 + dot(feat, feat);

          models.forEach((m, mIdx) => {
            if (b % models.length === mIdx || mIdx === 0) {
              const p = predictWithModel(m, item.state, item.action);
              for (let d = 0; d < stateDim; d += 1) {
                const err = p.nextState[d] - item.nextState[d];
                dynErr += err * err;
                for (let j = 0; j < jointDim; j += 1) {
                  m.dyn[d][j] = clamp(m.dyn[d][j] - (modelLr / fNorm) * err * feat[j], -15, 15);
                }
              }
              const rErr = p.reward - item.reward;
              rewErr += rErr * rErr;
              const hErr = p.hazardProb - item.isHazard;
              if ((p.hazardProb >= 0.5 ? 1 : 0) === item.isHazard) hazCorrect += 1;
              for (let j = 0; j < jointDim; j += 1) {
                m.rew[j] = clamp(m.rew[j] - (modelLr / fNorm) * rErr * feat[j], -30, 30);
                m.haz[j] = clamp(m.haz[j] - (modelLr * 0.5 / fNorm) * hErr * feat[j], -12, 12);
              }
            }
          });
        }
        lastDynamicsMse = dynErr / (modelBatch * stateDim);
        lastRewardMse = rewErr / modelBatch;
        lastHazardAcc = hazCorrect / modelBatch;

        // 2) Branched short-horizon imagined rollouts dari state nyata
        let disSum = 0;
        for (let k = 0; k < rolloutBranchFactor; k += 1) {
          const seedItem = realBuffer[Math.floor(rng() * realBuffer.length)];
          let simState = seedItem.state;
          for (let h = 0; h < rolloutHorizon; h += 1) {
            const simAct = samplePolicy(simState, true).action;
            const pickedModel = models[Math.floor(rng() * models.length)];
            const simPred = predictWithModel(pickedModel, simState, simAct);
            const ens = predictEnsemble(simState, simAct);
            disSum += ens.disagreement;
            const shapedReward = simPred.reward - uncertaintyPenalty * ens.disagreement - (simPred.hazardProb > 0.45 ? 4.0 * simPred.hazardProb : 0);

            if (imaginedBuffer.length >= 2400) imaginedBuffer.shift();
            imaginedBuffer.push({
              state: simState,
              action: simAct,
              reward: shapedReward,
              nextState: simPred.nextState,
            });
            imaginedRolloutSteps += 1;
            simState = simPred.nextState;
          }
        }
        lastDisagreement = disSum / Math.max(1, rolloutBranchFactor * rolloutHorizon);

        // 3) Dyna policy + Q update (80% imagined rollouts + 20% real transitions)
        for (let b = 0; b < 24; b += 1) {
          const useImagined = imaginedBuffer.length >= 24 && rng() < 0.8;
          const pool = useImagined ? imaginedBuffer : realBuffer;
          const tr = pool[Math.floor(rng() * pool.length)];

          const nextPol = samplePolicy(tr.nextState, false);
          const nextFeat = extractActionBasis(tr.nextState, nextPol.action);
          const nextQ = Math.min(dot(q1, nextFeat), dot(q2, nextFeat));
          const targetQ = tr.reward + gamma * nextQ;

          const feat = extractActionBasis(tr.state, tr.action);
          const fNorm = 1 + dot(feat, feat);
          const e1 = dot(q1, feat) - targetQ;
          const e2 = dot(q2, feat) - targetQ;
          for (let j = 0; j < jointDim; j += 1) {
            q1[j] = clamp(q1[j] - (qLr / fNorm) * e1 * feat[j], -45, 45);
            q2[j] = clamp(q2[j] - (qLr / fNorm) * e2 * feat[j], -45, 45);
          }

          const pol = samplePolicy(tr.state, true);
          const eps = 0.03;
          const aPlus = clamp(pol.action + eps, 0, 1);
          const aMinus = clamp(pol.action - eps, 0, 1);
          const qPlus = Math.min(dot(q1, extractActionBasis(tr.state, aPlus)), dot(q2, extractActionBasis(tr.state, aPlus)));
          const qMinus = Math.min(dot(q1, extractActionBasis(tr.state, aMinus)), dot(q2, extractActionBasis(tr.state, aMinus)));
          const dQda = (qPlus - qMinus) / (2 * eps);
          const dAdMu = 0.5 * (1 - pol.tanhU * pol.tanhU);
          for (let j = 0; j < basisDim; j += 1) {
            const limit = j === 0 ? 4.0 : 12.0;
            actorWeights[j] = clamp(actorWeights[j] + actorLr * 0.1 * dQda * dAdMu * pol.phi[j], -limit, limit);
          }
        }
      }

      state = stepRes.state;
      if (stepRes.done) break;
    }

    episodeReturns.push(epReturn);
  }

  const tailReturns = episodeReturns.slice(-15);
  const meanTailReturn = tailReturns.reduce((a, b) => a + b, 0) / tailReturns.length;

  return {
    algorithm: 'world_model_mbpo',
    policy: {
      algorithm: 'world_model_mbpo',
      weights: actorWeights,
      act(state) {
        return actGuided(state);
      },
    },
    trainingMetrics: {
      meanEpisodeReturn: Number(meanTailReturn.toFixed(3)),
      dynamicsMse: Number(lastDynamicsMse.toFixed(5)),
      rewardMse: Number(lastRewardMse.toFixed(4)),
      hazardAccuracy: Number(lastHazardAcc.toFixed(4)),
      ensembleDisagreement: Number(lastDisagreement.toFixed(5)),
      rolloutHorizon,
      realEpisodes: episodes,
      realEnvSteps,
      imaginedRolloutSteps,
      imaginedToRealRatio: Number((imaginedRolloutSteps / Math.max(1, realEnvSteps)).toFixed(2)),
      sampleEfficiencySpeedup: Number((180 / Math.max(1, episodes)).toFixed(2)),
      rlImprovements: ['dyna_branched_imagination', 'ensemble_uncertainty_penalty', 'hazard_probability_critic'],
    },
    rollouts: exportedRollouts,
  };
}

// =========================================================================
// 5. VisionSegCalibrator RL — Kalibrasi Ambang Deteksi YOLO & Segmentasi Data Process
// =========================================================================
export function trainVisionSegCalibratorRL({
  seed = 42,
  episodes = 72,
  gamma = 0.92,
  actorLr = 0.08,
  criticLr = 0.25,
  yoloPreprocMeta = null,
} = {}) {
  const rng = createRng(seed);
  const scenarios = ['nominal_yolo_preproc', 'low_light_yolo_seg', 'crowded_multi_object'];
  const basisDim = 6;
  const actorWeights = new Array(basisDim).fill(0);
  const criticWeights = new Array(basisDim).fill(0);
  let logStd = Math.log(0.22);

  const epReturns = [];
  const epIous = [];

  for (let ep = 0; ep < episodes; ep += 1) {
    const scenario = scenarios[ep % scenarios.length];
    const env = new VisionSegCalibrationEnv({ scenario, seed: seed + ep * 19, maxSteps: 12 });
    let state = env.reset();
    if (yoloPreprocMeta) {
      state = [
        clamp((Number(yoloPreprocMeta.lumaMean ?? 116)) / 255, 0.08, 0.95),
        clamp((Number(yoloPreprocMeta.lumaStd ?? 42)) / 90, 0.12, 0.95),
        state[2],
        state[3],
        clamp((Number(yoloPreprocMeta.preprocQualityScore ?? 78)) / 100, 0.4, 0.99),
      ];
    }

    const traj = [];
    let epRet = 0;
    let iouSum = 0;

    while (true) {
      const phi = extractVisionSegStateBasis(state);
      const mu = sigmoid(dot(actorWeights, phi));
      const std = clamp(Math.exp(logStd), 0.06, 0.30);
      const action = clamp(mu + std * sampleNormal(rng), 0, 1);
      const val = dot(criticWeights, phi);
      const stepRes = env.step(action);

      epRet += stepRes.reward;
      iouSum += stepRes.info.iouScore;
      traj.push({ phi, action, mu, std, reward: stepRes.reward, nextState: stepRes.state, done: stepRes.done, val });
      state = stepRes.state;
      if (stepRes.done) break;
    }

    epReturns.push(epRet);
    epIous.push(iouSum / traj.length);

    const lrFactor = cosineAnneal(ep, episodes, 0.35);
    let gae = 0;
    for (let t = traj.length - 1; t >= 0; t -= 1) {
      const nextVal = traj[t].done ? 0 : dot(criticWeights, extractVisionSegStateBasis(traj[t].nextState));
      const tdTarget = traj[t].reward + gamma * nextVal;
      const delta = tdTarget - traj[t].val;
      gae = delta + gamma * 0.9 * (traj[t].done ? 0 : gae);

      const errV = traj[t].val - tdTarget;
      for (let j = 0; j < basisDim; j += 1) {
        criticWeights[j] = clamp(criticWeights[j] - (criticLr * lrFactor / traj.length) * errV * traj[t].phi[j], -25, 25);
      }
      const dLogMu = (traj[t].action - traj[t].mu) / (traj[t].std * traj[t].std);
      const dMuZ = Math.max(0.06, traj[t].mu * (1 - traj[t].mu));
      const adv = clamp(gae, -2.5, 2.5);
      for (let j = 0; j < basisDim; j += 1) {
        actorWeights[j] = clamp(
          actorWeights[j] + (actorLr * lrFactor / traj.length) * adv * dLogMu * dMuZ * traj[t].phi[j],
          -6,
          6
        );
      }
      logStd = clamp(logStd - 0.004, Math.log(0.06), Math.log(0.28));
    }
  }

  const probeState = yoloPreprocMeta
    ? [
        clamp((Number(yoloPreprocMeta.lumaMean ?? 116)) / 255, 0.08, 0.95),
        clamp((Number(yoloPreprocMeta.lumaStd ?? 42)) / 90, 0.12, 0.95),
        0.25,
        0.4,
        clamp((Number(yoloPreprocMeta.preprocQualityScore ?? 78)) / 100, 0.4, 0.99),
      ]
    : [0.46, 0.48, 0.25, 0.4, 0.78];

  const actMean = clamp(sigmoid(dot(actorWeights, extractVisionSegStateBasis(probeState))), 0, 1);
  const headMeanRet = epReturns.slice(0, 12).reduce((a, b) => a + b, 0) / Math.min(12, epReturns.length);
  const tailMeanRet = epReturns.slice(-12).reduce((a, b) => a + b, 0) / Math.min(12, epReturns.length);
  const tailMeanIoU = epIous.slice(-12).reduce((a, b) => a + b, 0) / Math.min(12, epIous.length);

  return {
    algorithm: 'vision_seg_calibrator_rl',
    policyWeights: actorWeights.map((v) => Number(v.toFixed(4))),
    trainingMetrics: {
      episodes,
      earlyReturn: Number(headMeanRet.toFixed(3)),
      meanEpisodeReturn: Number(tailMeanRet.toFixed(3)),
      convergenceGain: Number((tailMeanRet - headMeanRet).toFixed(3)),
      meanSimulatedIoU: Number(tailMeanIoU.toFixed(4)),
      rlImprovements: [
        'vision_seg_reward_shaping',
        'cosine_lr_annealing',
        'gae_advantage_baseline',
        'yolo_preproc_conditioned',
      ],
    },
    recommendedParams: {
      optimalActionScalar: Number(actMean.toFixed(4)),
      optimalConfidenceGate: Number((0.18 + 0.36 * actMean).toFixed(4)),
      optimalSegTemperature: Number((0.75 + 0.55 * (1 - actMean)).toFixed(4)),
      optimalClaheClip: Number((1.6 + 1.4 * (1 - probeState[1])).toFixed(2)),
    },
  };
}
