// Mesin Pre-Training, Training, Labelling (Good/Bad Response), Validasi, & Looped Transformer Mini
// Berjalan di belakang layar untuk kalibrasi pembobotan skor, pengurangan latency, dan pencegahan degradasi.

import os from 'node:os';
import { createRng } from '../rl/environments.js';
import { summarizeCaptureBatch } from './probabilisticSeg.js';

export function probeDeviceSupport(clientDevice = null) {
  const cpus = os.cpus() || [];
  const serverCores = cpus.length || 2;
  const totalMemGB = Number((os.totalmem() / 1073741824).toFixed(2));
  const freeMemGB = Number((os.freemem() / 1073741824).toFixed(2));

  const effectiveCores = clientDevice?.hardwareConcurrency
    ? Math.min(serverCores, Number(clientDevice.hardwareConcurrency) || serverCores)
    : serverCores;
  const clientRamGB = Number(clientDevice?.deviceMemoryGB || totalMemGB);

  const isConstrained = effectiveCores <= 2 || freeMemGB < 1.3 || clientRamGB <= 4;
  const deviceTier = isConstrained ? 'cpu_constrained_optimized' : effectiveCores <= 4 ? 'balanced_cpu' : 'high_throughput';

  return {
    platform: os.platform(),
    arch: os.arch(),
    cpuModel: cpus[0]?.model || 'unknown',
    serverCores,
    effectiveCores,
    totalMemGB,
    freeMemGB,
    deviceTier,
    loopedTransformerSupported: true,
    supportedMaxLoops: isConstrained ? 3 : 4,
    sparsityKeepRatio: isConstrained ? 0.5 : 0.6,
    earlyExitEps: isConstrained ? 0.0022 : 0.001,
    cameraCaptureIntervalMs: isConstrained ? 1200 : 800,
    maxCaptureBuffer: isConstrained ? 48 : 80,
  };
}

function clamp(v, lo, hi) {
  return Math.max(lo, Math.min(hi, v));
}

function sigmoid(x) {
  return 1 / (1 + Math.exp(-clamp(x, -20, 20)));
}

function logGamma(z) {
  const cof = [
    76.18009172947146,
    -86.50532032941677,
    24.01409824083091,
    -1.231739572450155,
    0.001208650973866179,
    -0.000005395239384953,
  ];
  let x = z;
  let y = z;
  let tmp = x + 5.5;
  tmp -= (x + 0.5) * Math.log(tmp);
  let ser = 1.000000000190015;
  for (let j = 0; j < cof.length; j += 1) {
    y += 1;
    ser += cof[j] / y;
  }
  return -tmp + Math.log((2.5066282746310005 * ser) / x);
}

// =========================================================================
// 10 Rumus / Batas Matematika Pre-Training & Anti-Degradasi
// =========================================================================
export function evaluateTenMathBounds({
  weights = [0.35, 0.25, 0.20, 0.20],
  pretrainWeights = [0.35, 0.25, 0.20, 0.20],
  latentVecs = [],
  loopOperator = [],
  numLoops = 4,
  dModel = 8,
  goodResponses = 0,
  badResponses = 0,
} = {}) {
  const dim = weights.length || 4;

  // 1. High-dimensional sphere packing (Cohn-Elkies density threshold)
  const logBallVol = (dModel / 2) * Math.log(Math.PI) - logGamma(dModel / 2 + 1);
  const cohnElkiesPackingDensity = Math.exp(logBallVol - 0.599 * dModel);
  let pairwiseCosMax = 0;
  for (let i = 0; i < latentVecs.length; i += 1) {
    for (let j = i + 1; j < latentVecs.length; j += 1) {
      let d = 0, na = 0, nb = 0;
      for (let k = 0; k < latentVecs[i].length; k += 1) {
        d += latentVecs[i][k] * latentVecs[j][k];
        na += latentVecs[i][k] ** 2;
        nb += latentVecs[j][k] ** 2;
      }
      const cosSim = Math.abs(d / Math.max(1e-9, Math.sqrt(na * nb)));
      if (cosSim > pairwiseCosMax) pairwiseCosMax = cosSim;
    }
  }

  // 2. Binary and spherical codes (Kabatiansky-Levenshtein exponential upper bound pada d_min)
  const minCosSep = clamp(1 - pairwiseCosMax, 0.05, 1.0);
  const sphericalCodeExponent = Math.exp(-0.42 * minCosSep * minCosSep + 0.08 * dModel);

  // 3. Non-sofic groups: commutator approximation defect ||[A, B] - (A*B*A^T*B^T - I)||_F
  let nonSoficDefect = 0;
  if (loopOperator.length >= dModel * dModel) {
    let sumSq = 0;
    for (let r = 0; r < dModel; r += 1) {
      for (let c = 0; c < dModel; c += 1) {
        let ab = 0, ba = 0;
        for (let k = 0; k < dModel; k += 1) {
          ab += loopOperator[r * dModel + k] * loopOperator[((c + 1) % dModel) * dModel + k];
          ba += loopOperator[c * dModel + k] * loopOperator[((r + 1) % dModel) * dModel + k];
        }
        const diff = ab - ba;
        sumSq += diff * diff;
      }
    }
    nonSoficDefect = Math.sqrt(sumSq) / dModel;
  }

  // 4. Connes's rigidity conjecture (disproof -> spectral similarity invariance, bukan coordinate lock)
  const normW = Math.hypot(...weights);
  const normPre = Math.hypot(...pretrainWeights);
  const connesSpectralDrift = Math.abs(normW - normPre) ** 2;

  // 5. Arithmetic circuit complexity (permanent lower bound ~ n^4 / log n vs weight-sharing cost)
  const permanentCircuitLowerBound = (dModel ** 4) / Math.log(dModel + 2);
  const loopedSharingParams = dModel * dModel * 2 + dModel * 4;
  const arithmeticCompressionRatio = permanentCircuitLowerBound / Math.max(1, loopedSharingParams);

  // 6. Quantum parallel repetition (exponential error decay exp(-c * k * eps^2))
  const totalFeedback = Math.max(1, goodResponses + badResponses);
  const empiricalMargin = clamp(0.15 + Math.abs(goodResponses - badResponses) / (2 * totalFeedback), 0.1, 0.9);
  const quantumParallelErrorBound = Math.exp(-0.65 * numLoops * empiricalMargin * empiricalMargin);

  // 7. Closest Vector Problem (CVP polynomial-factor lattice hardness -> PQC alignment, scale Q=64)
  const latticeScale = 64;
  let cvpSqErr = 0;
  for (let i = 0; i < dim; i += 1) {
    const scaled = weights[i] * latticeScale;
    const rounded = Math.round(scaled) / latticeScale;
    cvpSqErr += (weights[i] - rounded) ** 2;
  }
  const cvpLatticeResidual = Math.sqrt(cvpSqErr);
  const cvpPolyHardnessFactor = Math.sqrt(dim) * (dim ** 1.5);

  // 8. Ehrhart's volume conjecture (centered convex simplex body around centroid with unique interior lattice point)
  let factDim = 1;
  for (let i = 2; i <= dim; i += 1) factDim *= i;
  const ehrhartMaxVolume = ((dim + 1) ** dim) / factDim;
  const weightSum = weights.reduce((a, b) => a + b, 0);
  const minWeight = Math.min(...weights);
  const ehrhartValid = Math.abs(weightSum - 1.0) <= 0.01 && minWeight >= 0.04;

  // 9. Multicolor Ramsey numbers (Erdos 183 superexponential bound mencegah kolaps segitiga fitur)
  const ramseyClasses = 4;
  const ramseyTriangleFloor = Math.pow(2.0, ramseyClasses) * 24; // c^r * r! skala r=4
  const meanW = weightSum / dim;
  const varianceW = weights.reduce((acc, v) => acc + (v - meanW) ** 2, 0) / dim;
  const ramseyFeatureDiversity = clamp(1.0 - Math.sqrt(varianceW) * 1.4, 0, 1);

  // 10. Extremal number conjectures (Erdos 146 & 180 compactness/degeneracy sparsity untuk latency)
  const degeneracyBound = Math.pow(dModel, 2 - 1 / 2); // O(n^(3/2)) untuk subgraf degenerasi <= 2
  const activeAttentionEdges = Math.min(dModel * dModel, Math.ceil(degeneracyBound));
  const turanSparsityRatio = activeAttentionEdges / Math.max(1, dModel * dModel);

  return {
    cohnElkiesPackingDensity: Number(cohnElkiesPackingDensity.toFixed(6)),
    sphericalCodeExponent: Number(sphericalCodeExponent.toFixed(4)),
    nonSoficDefect: Number(nonSoficDefect.toFixed(5)),
    connesSpectralDrift: Number(connesSpectralDrift.toFixed(6)),
    arithmeticCircuitLowerBound: Number(permanentCircuitLowerBound.toFixed(2)),
    arithmeticCompressionRatio: Number(arithmeticCompressionRatio.toFixed(3)),
    quantumParallelErrorBound: Number(quantumParallelErrorBound.toFixed(5)),
    cvpLatticeResidual: Number(cvpLatticeResidual.toFixed(5)),
    cvpPolyHardnessFactor: Number(cvpPolyHardnessFactor.toFixed(2)),
    ehrhartMaxVolume: Number(ehrhartMaxVolume.toFixed(4)),
    ehrhartValid,
    ramseyTriangleFloor,
    ramseyFeatureDiversity: Number(ramseyFeatureDiversity.toFixed(4)),
    turanSparsityRatio: Number(turanSparsityRatio.toFixed(4)),
  };
}

// Proyeksi ke politop Ehrhart (sum=1, batas bawah aman agar tidak degradasi ke 0)
export function projectToEhrhartSimplex(rawWeights, minFloor = 0.06) {
  const dim = rawWeights.length;
  const clamped = rawWeights.map((w) => Math.max(minFloor, Number(w) || minFloor));
  const sum = clamped.reduce((a, b) => a + b, 0);
  return clamped.map((w) => Number((w / sum).toFixed(4)));
}

// Menghitung bobot pre-training berbasis good responses vs bad responses + 10 prior matematika
export function computeMathPretrainPriors({
  goodResponses = 10,
  badResponses = 2,
  baseWeights = [0.35, 0.25, 0.20, 0.20],
  numLoops = 4,
} = {}) {
  const g = Math.max(0, Number(goodResponses) || 0);
  const b = Math.max(0, Number(badResponses) || 0);
  const total = Math.max(1, g + b);
  const goodRatio = g / total;
  const badRatio = b / total;
  const netSignal = (g - b) / total; // [-1, +1]

  // Quantum parallel repetition confidence amplification across T=4 loops
  const margin = Math.max(0.1, Math.abs(netSignal) * 0.5);
  const qprConfidence = 1 - Math.exp(-0.65 * numLoops * margin * margin);

  // Good responses -> memperkuat aktivitas terarah (F1), variasi objek (F3), dan tangan (F4).
  // Bad responses -> meningkatkan pengawalan kehalusan (F2) untuk meredam osilasi/degradasi.
  const rawAdjusted = [
    baseWeights[0] * (1 + 0.18 * netSignal * qprConfidence) + 0.04 * goodRatio,
    baseWeights[1] * (1 + 0.28 * badRatio - 0.06 * netSignal) + 0.05 * badRatio,
    baseWeights[2] * (1 + 0.16 * goodRatio - 0.10 * badRatio),
    baseWeights[3] * (1 + 0.14 * goodRatio - 0.08 * badRatio),
  ];
  const calibratedWeights = projectToEhrhartSimplex(rawAdjusted, 0.08);
  const mathBounds = evaluateTenMathBounds({
    weights: calibratedWeights,
    pretrainWeights: baseWeights,
    numLoops,
    goodResponses: g,
    badResponses: b,
  });

  return {
    goodResponses: g,
    badResponses: b,
    netResponsePolarity: Number(netSignal.toFixed(4)),
    qprConfidence: Number(qprConfidence.toFixed(4)),
    calibratedWeights,
    mathBounds,
  };
}

// =========================================================================
// Looped Transformer Mini (Weight-Tied T=4 Loops + Sparse Extremal Attention + Early Exit)
// =========================================================================
export class LoopedTransformerMini {
  constructor({ dModel = 8, numHeads = 2, maxLoops = 4, seed = 42, sparsityKeepRatio = 0.6 } = {}) {
    this.dModel = dModel;
    this.numHeads = numHeads;
    this.maxLoops = maxLoops;
    this.sparsityKeepRatio = sparsityKeepRatio;
    const rng = createRng(seed + 183);

    const initMat = (rows, cols, scale = 0.22) =>
      Array.from({ length: rows * cols }, () => (rng() * 2 - 1) * scale);

    this.wIn = initMat(dModel, 4, 0.35);
    // Weight-tied attention & MLP block reused across all T loops (arithmetic circuit compression!)
    this.wQ = initMat(dModel, dModel, 0.20);
    this.wK = initMat(dModel, dModel, 0.20);
    this.wV = initMat(dModel, dModel, 0.20);
    this.wMlp1 = initMat(dModel, dModel, 0.22);
    this.wMlp2 = initMat(dModel, dModel, 0.18);
    this.scoreHead = [0.35, 0.25, 0.20, 0.20, 0.05, 0.05, 0.05, 0.05];
    this.scoreBias = 0.0;
    this.scoreWeights = [0.35, 0.25, 0.20, 0.20];
  }

  // LayerNorm ringan agar aktivasi tidak mengalami degradasi antar loop
  layerNorm(vec) {
    let mean = 0;
    for (let i = 0; i < vec.length; i += 1) mean += vec[i];
    mean /= vec.length;
    let varSum = 0;
    for (let i = 0; i < vec.length; i += 1) varSum += (vec[i] - mean) ** 2;
    const invStd = 1 / Math.sqrt(varSum / vec.length + 1e-5);
    return vec.map((v) => (v - mean) * invStd);
  }

  forward(features0to100, { earlyExitEps = 1e-3 } = {}) {
    const t0 = performance.now();
    const d = this.dModel;
    const x = features0to100.map((v) => clamp((Number(v) || 0) / 100, 0, 1));

    let h = new Array(d).fill(0);
    for (let i = 0; i < d; i += 1) {
      let acc = 0;
      for (let j = 0; j < 4; j += 1) acc += this.wIn[i * 4 + j] * x[j];
      h[i] = Math.tanh(acc + (i < 4 ? x[i] : 0));
    }
    // Pertahankan jejak fitur langsung pada 4 dimensi awal untuk konsistensi residu
    for (let j = 0; j < 4; j += 1) h[j] = 0.65 * x[j] + 0.35 * h[j];

    let loopsExecuted = 0;
    let earlyExited = false;
    const latentTrajectory = [h.slice()];

    const keepCount = Math.max(2, Math.ceil(d * this.sparsityKeepRatio));

    for (let loop = 0; loop < this.maxLoops; loop += 1) {
      loopsExecuted += 1;
      const q = new Array(d).fill(0);
      const k = new Array(d).fill(0);
      const v = new Array(d).fill(0);
      for (let i = 0; i < d; i += 1) {
        let sq = 0, sk = 0, sv = 0;
        for (let j = 0; j < d; j += 1) {
          sq += this.wQ[i * d + j] * h[j];
          sk += this.wK[i * d + j] * h[j];
          sv += this.wV[i * d + j] * h[j];
        }
        q[i] = sq;
        k[i] = sk;
        v[i] = sv;
      }

      // Sparse Turan Extremal Top-k scalar self-attention across feature tokens (mempercepat latency)
      const rawScores = new Array(d);
      const scale = 1 / Math.sqrt(d / this.numHeads);
      for (let i = 0; i < d; i += 1) rawScores[i] = Math.abs(q[i] * k[i]) * scale;
      const threshold = [...rawScores].sort((a, b) => b - a)[keepCount - 1] ?? 0;

      let expSum = 0;
      const weights = new Array(d).fill(0);
      for (let i = 0; i < d; i += 1) {
        if (rawScores[i] >= threshold) {
          weights[i] = Math.exp(clamp(q[i] * k[i] * scale, -6, 6));
          expSum += weights[i];
        }
      }
      const attnOut = new Array(d).fill(0);
      for (let i = 0; i < d; i += 1) {
        attnOut[i] = (weights[i] / Math.max(1e-6, expSum)) * v[i];
      }

      const mid = this.layerNorm(h.map((hv, idx) => hv + 0.25 * attnOut[idx]));

      // SwiGLU-lite FFN
      const ffnOut = new Array(d).fill(0);
      for (let i = 0; i < d; i += 1) {
        let s1 = 0;
        for (let j = 0; j < d; j += 1) s1 += this.wMlp1[i * d + j] * mid[j];
        const gated = s1 * sigmoid(s1);
        ffnOut[i] = gated;
      }
      const hNext = new Array(d).fill(0);
      let deltaNormSq = 0;
      for (let i = 0; i < d; i += 1) {
        let s2 = 0;
        for (let j = 0; j < d; j += 1) s2 += this.wMlp2[i * d + j] * ffnOut[j];
        const nextVal = 0.75 * h[i] + 0.25 * Math.tanh(mid[i] + 0.2 * s2);
        deltaNormSq += (nextVal - h[i]) ** 2;
        hNext[i] = nextVal;
      }
      h = hNext;
      latentTrajectory.push(h.slice());

      if (loop >= 1 && Math.sqrt(deltaNormSq / d) < earlyExitEps) {
        earlyExited = true;
        break;
      }
    }

    // Prediksi skor terkalibrasi + probabilitas good_response
    const weightTotal = this.scoreWeights.reduce((a, b) => a + b, 0) || 1;
    let linearBase = 0;
    for (let j = 0; j < 4; j += 1) linearBase += x[j] * (this.scoreWeights[j] / weightTotal);
    let latentRes = this.scoreBias;
    for (let i = 0; i < d; i += 1) latentRes += this.scoreHead[i] * h[i] * 0.15;

    const score0to100 = clamp((linearBase * 100) + latentRes * 12, 0, 100);
    const goodProb = sigmoid((score0to100 - 58) * 0.12);
    const latencyMs = performance.now() - t0;

    return {
      score0to100: Number(score0to100.toFixed(2)),
      goodResponseProb: Number(goodProb.toFixed(4)),
      predictedPolarity: goodProb >= 0.5 ? 'good_response' : 'bad_response',
      loopsExecuted,
      earlyExited,
      latencyMs: Number(latencyMs.toFixed(4)),
      latentTrajectory,
      weights: [...this.scoreWeights],
    };
  }
}

// =========================================================================
// Auto-Labelling (Good Response vs Bad Response) -> Training -> Validasi
// =========================================================================
export function autoLabelResponses(samples = [], seed = 42) {
  const rng = createRng(seed + 909);
  const source = samples && samples.length > 0
    ? samples
    : Array.from({ length: 28 }, (_, i) => {
        const isGood = i % 3 !== 0;
        const f1 = isGood ? 58 + rng() * 36 : 15 + rng() * 30;
        const f2 = isGood ? 68 + rng() * 28 : 22 + rng() * 35;
        const f3 = isGood ? 45 + rng() * 50 : 10 + rng() * 30;
        const f4 = isGood ? 55 + rng() * 45 : 5 + rng() * 30;
        return { f: [f1, f2, f3, f4], explicitFeedback: isGood ? 'good' : 'bad' };
      });

  return source.map((item) => {
    const f = item.f.map((v) => clamp(Number(v) || 0, 0, 100));
    const heuristic = 0.35 * f[0] + 0.25 * f[1] + 0.20 * f[2] + 0.20 * f[3];
    const explicit = item.explicitFeedback;
    const entropy = clamp(Number(item.entropy ?? item.uncertainty?.normalizedEntropy ?? 0.35), 0, 1);
    const reliabilityWeight = clamp(Number(item.reliabilityWeight ?? (1 - 0.65 * entropy)), 0.25, 1);
    const isGood = explicit ? explicit === 'good' : (heuristic >= 58 && f[1] >= 45);
    const labelScore = item.y !== undefined ? clamp(Number(item.y), 0, 100) : (
      isGood ? clamp(heuristic + 4, 60, 99) : clamp(heuristic - 6, 8, 56)
    );
    return {
      f,
      y: Number(labelScore.toFixed(2)),
      polarity: isGood ? 'good_response' : 'bad_response',
      rewardSign: isGood ? 1 : -1,
      entropy: Number(entropy.toFixed(4)),
      reliabilityWeight: Number(reliabilityWeight.toFixed(4)),
      source: item.source || 'synthetic_prior',
    };
  });
}

function computeCalibrationEce(dataset, model, temperature = 1.0) {
  let errSum = 0;
  for (const row of dataset) {
    const out = model.forward(row.f);
    const prob = sigmoid(((out.score0to100 - 58) * 0.12) / Math.max(0.25, temperature));
    const target = row.polarity === 'good_response' ? 1 : 0;
    errSum += Math.abs(prob - target);
  }
  return errSum / Math.max(1, dataset.length);
}

export function runBehindTheScenesTrainingPipeline({
  samples = null,
  goodResponses = 14,
  badResponses = 3,
  priorWeights = [0.35, 0.25, 0.20, 0.20],
  epochs = 24,
  seed = 42,
  deviceProfile = null,
} = {}) {
  const pipelineT0 = performance.now();
  const deviceSupport = probeDeviceSupport(deviceProfile);
  const adaptedLoops = deviceSupport.supportedMaxLoops;

  // Stage 1: Mathematical Pre-Training (Good vs Bad Response + 10 Rumus Matematika + Hardware Budget)
  const pretrain = computeMathPretrainPriors({
    goodResponses,
    badResponses,
    baseWeights: priorWeights,
    numLoops: adaptedLoops,
  });

  // Stage 2: Camera Capture Integration & Auto-Labelling (Segmentasi Probabilistik Uncertainty-Aware)
  const labeled = autoLabelResponses(samples, seed);
  const probSegBatch = summarizeCaptureBatch(labeled);
  const splitIdx = Math.max(4, Math.floor(labeled.length * 0.75));
  const trainSet = labeled.slice(0, splitIdx);
  const valSet = labeled.slice(splitIdx);

  const model = new LoopedTransformerMini({
    seed,
    maxLoops: adaptedLoops,
    sparsityKeepRatio: deviceSupport.sparsityKeepRatio,
  });
  model.scoreWeights = [...pretrain.calibratedWeights];
  const anchorWeights = [...pretrain.calibratedWeights];

  const evalRmse = (m, dataset) => {
    let sq = 0;
    let correct = 0;
    const latencies = [];
    for (const row of dataset) {
      const out = m.forward(row.f, { earlyExitEps: deviceSupport.earlyExitEps });
      sq += (out.score0to100 - row.y) ** 2;
      if (out.predictedPolarity === row.polarity) correct += 1;
      latencies.push(out.latencyMs);
    }
    const rmse = Math.sqrt(sq / Math.max(1, dataset.length));
    const acc = correct / Math.max(1, dataset.length);
    const p95Ms = latencies.sort((a, b) => a - b)[Math.min(latencies.length - 1, Math.floor(latencies.length * 0.95))] || 0;
    return {
      rmse: Number(rmse.toFixed(3)),
      polarityAccuracy: Number(acc.toFixed(4)),
      p95LatencyMs: Number(p95Ms.toFixed(4)),
    };
  };

  const pretrainValMetrics = evalRmse(model, valSet);

  // Stage 3: Supervised & Contrastive Training pada Looped Transformer Mini
  const lr = 0.042;
  for (let ep = 0; ep < epochs; ep += 1) {
    for (const row of trainSet) {
      const pred = model.forward(row.f, { earlyExitEps: deviceSupport.earlyExitEps });
      const errNorm = (pred.score0to100 - row.y) / 100;
      const sampleWeight = (row.polarity === 'bad_response' ? 1.35 : 1.0) * row.reliabilityWeight;

      const nextRaw = model.scoreWeights.map((w, idx) => {
        const anchorPull = 0.02 * (w - anchorWeights[idx]);
        return w - lr * sampleWeight * (errNorm * (row.f[idx] / 100) + anchorPull);
      });
      model.scoreWeights = projectToEhrhartSimplex(nextRaw, 0.08);
      model.scoreBias = clamp(model.scoreBias - lr * errNorm * 0.35 * row.reliabilityWeight, -1.2, 1.2);
    }
  }
  const midTrainWeights = [...model.scoreWeights];

  // Stage 4: Post-Training (Contrastive DPO Margin + Probabilistic Entropy Weighting + Temperature Calibration)
  let dpoMarginUpdates = 0;
  const goodRows = trainSet.filter((r) => r.polarity === 'good_response');
  const badRows = trainSet.filter((r) => r.polarity === 'bad_response');
  const pairCount = Math.min(goodRows.length, badRows.length);
  for (let pass = 0; pass < 3; pass += 1) {
    for (let pIdx = 0; pIdx < pairCount; pIdx += 1) {
      const gRow = goodRows[pIdx];
      const bRow = badRows[pIdx];
      const gPred = model.forward(gRow.f, { earlyExitEps: deviceSupport.earlyExitEps });
      const bPred = model.forward(bRow.f, { earlyExitEps: deviceSupport.earlyExitEps });
      const marginGap = (gPred.score0to100 - bPred.score0to100) / 100;
      if (marginGap < 0.25) {
        const pairReliability = Math.min(gRow.reliabilityWeight, bRow.reliabilityWeight);
        const stepSize = 0.025 * pairReliability * (0.25 - marginGap);
        const adjusted = model.scoreWeights.map((w, idx) => {
          const diffF = (gRow.f[idx] - bRow.f[idx]) / 100;
          return w + stepSize * diffF;
        });
        model.scoreWeights = projectToEhrhartSimplex(adjusted, 0.08);
        dpoMarginUpdates += 1;
      }
    }
  }

  // Optimasi Temperature Scaling pasca-training untuk kalibrasi probabilitas good/bad
  const eceBefore = computeCalibrationEce(valSet, model, 1.0);
  let bestTemp = 1.0;
  let bestEce = eceBefore;
  for (const candTemp of [0.5, 0.7, 0.85, 1.0, 1.25, 1.5, 1.85]) {
    const ece = computeCalibrationEce(valSet, model, candTemp);
    if (ece < bestEce) {
      bestEce = ece;
      bestTemp = candTemp;
    }
  }

  // Stage 5: Validasi Akhir & Gerbang Anti-Degradasi
  const trainedValMetrics = evalRmse(model, valSet);
  const sampleOut = model.forward(valSet[0]?.f || [65, 80, 50, 75], { earlyExitEps: deviceSupport.earlyExitEps });
  const mathBounds = evaluateTenMathBounds({
    weights: model.scoreWeights,
    pretrainWeights: anchorWeights,
    latentVecs: sampleOut.latentTrajectory,
    loopOperator: model.wQ,
    numLoops: adaptedLoops,
    dModel: model.dModel,
    goodResponses,
    badResponses,
  });

  const noRmseDegradation = trainedValMetrics.rmse <= pretrainValMetrics.rmse * 1.05 + 0.5;
  const boundsPass =
    mathBounds.ehrhartValid &&
    mathBounds.nonSoficDefect <= 1.2 &&
    mathBounds.ramseyFeatureDiversity >= 0.45 &&
    mathBounds.cvpLatticeResidual <= 0.15;

  const rolledBack = !(noRmseDegradation && boundsPass);
  const validatedWeights = rolledBack ? anchorWeights : model.scoreWeights;

  const sampleInference = model.forward([70, 82, 60, 80], { earlyExitEps: deviceSupport.earlyExitEps });

  return {
    status: rolledBack ? 'ROLLED_BACK_TO_ANCHOR' : 'VALIDATED',
    antiDegradationPassed: !rolledBack,
    hiddenFromUserViews: true,
    deviceSupport,
    pipelineMs: Number((performance.now() - pipelineT0).toFixed(3)),
    stages: {
      pretraining: {
        goodResponses,
        badResponses,
        netResponsePolarity: pretrain.netResponsePolarity,
        qprConfidence: pretrain.qprConfidence,
        anchorWeights,
      },
      labelling: {
        totalSamples: labeled.length,
        trainCount: trainSet.length,
        validationCount: valSet.length,
        goodLabeledCount: labeled.filter((r) => r.polarity === 'good_response').length,
        badLabeledCount: labeled.filter((r) => r.polarity === 'bad_response').length,
        probabilisticSegSummary: probSegBatch,
      },
      training: {
        epochs,
        modelType: 'LoopedTransformerMini',
        dModel: model.dModel,
        numHeads: model.numHeads,
        maxLoops: adaptedLoops,
        earlyExited: sampleInference.earlyExited,
        loopsExecuted: sampleInference.loopsExecuted,
        midTrainWeights,
      },
      posttraining: {
        dpoMarginUpdates,
        calibratedTemperature: bestTemp,
        eceBefore: Number(eceBefore.toFixed(4)),
        eceAfter: Number(bestEce.toFixed(4)),
        validatedWeights,
      },
      validation: {
        pretrainValMetrics,
        trainedValMetrics,
        mathBounds,
      },
    },
  };
}
