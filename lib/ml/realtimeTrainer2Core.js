// Modul Fine-Tuning & Pelatihan Online Ringan (Audio/Suara & Deteksi Objek Real-Time)
// Dikalibrasi Khusus untuk Build/Runtime Machine: 2 CPU Cores · 8 GB RAM (Tanpa GPU)
// Fitur:
//   1. Penjaga Anggaran Memori & Thread (2 Cores, max working set 6144 MB, OS reserve 2048 MB).
//   2. Pelatihan Adaptor Audio (klasifikasi 4 topik + kalibrasi gain Wiener denoise) berbasis AdamW.
//   3. Pelatihan Adaptor Deteksi Objek Real-Time (kalibrasi ambang kepercayaan & refinement kelas).
//   4. Ring-buffer terkunci memori (maks 64 sampel per domain) agar pemakaian RAM konstan (< 32 MB).

import { execFileSync } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const ROOT_DIR = path.resolve(__dirname, '../..');
const PY_FINETUNE_SCRIPT = path.join(ROOT_DIR, 'python', 'finetune_2core_8gb.py');

const MAX_BUFFER_SAMPLES = 64;

const REALTIME_TRAINER_STATE = {
  audioSamples: [],
  visionSamples: [],
  audioSteps: 0,
  visionSteps: 0,
  recommendedConfidenceGate: 0.32,
  recommendedWienerAlpha: 1.35,
  lastAudioMetrics: null,
  lastVisionMetrics: null,
  audioHeadWeights: null,
  visionHeadWeights: null,
};

function clamp(v, lo, hi) {
  return Math.max(lo, Math.min(hi, v));
}

function roundDp(v, dp = 4) {
  const f = 10 ** dp;
  return Math.round(v * f) / f;
}

export function resetRealtime2CoreTrainerForTest() {
  REALTIME_TRAINER_STATE.audioSamples.length = 0;
  REALTIME_TRAINER_STATE.visionSamples.length = 0;
  REALTIME_TRAINER_STATE.audioSteps = 0;
  REALTIME_TRAINER_STATE.visionSteps = 0;
  REALTIME_TRAINER_STATE.recommendedConfidenceGate = 0.32;
  REALTIME_TRAINER_STATE.recommendedWienerAlpha = 1.35;
  REALTIME_TRAINER_STATE.lastAudioMetrics = null;
  REALTIME_TRAINER_STATE.lastVisionMetrics = null;
  REALTIME_TRAINER_STATE.audioHeadWeights = null;
  REALTIME_TRAINER_STATE.visionHeadWeights = null;
}

export function compute2Core8GbBudget({
  cpuCores = 2,
  ramMb = 8192,
  microBatchSize = 4,
  gradAccumSteps = 4,
  imgsz = 320,
  requestedFullModelParamsM = 0,
} = {}) {
  const cores = Math.max(1, Math.min(2, Math.round(Number(cpuCores) || 2)));
  const totalRam = Math.max(1024, Math.round(Number(ramMb) || 8192));
  const osReserveMb = 2048;
  const safeWorkingBudgetMb = totalRam - osReserveMb;
  const adapterParams = 16384 + 12288;
  const weightsAndAdamMb = (adapterParams * 16) / (1024 * 1024);
  const actMb = ((imgsz / 320) ** 2) * clamp(Number(microBatchSize) || 4, 1, 8) * 4.5 + 14.0;
  const peakMb = roundDp(weightsAndAdamMb + actMb, 3);
  const fullFp32Mb = roundDp((Math.max(0, Number(requestedFullModelParamsM) || 0) * 1e6 * 16) / (1024 * 1024), 2);

  return {
    machineSpec: { cpuCores: cores, totalRamMb: totalRam, gpuAvailable: false },
    threadConfig: {
      ompNumThreads: cores,
      blasThreads: cores,
      workerConcurrency: 1,
    },
    trainingPolicy: {
      microBatchSize: clamp(Math.round(Number(microBatchSize) || 4), 1, 8),
      gradAccumSteps: clamp(Math.round(Number(gradAccumSteps) || 4), 1, 8),
      effectiveBatchSize: clamp(Math.round(Number(microBatchSize) || 4), 1, 8) * clamp(Math.round(Number(gradAccumSteps) || 4), 1, 8),
      visionImgSize: imgsz <= 320 ? 320 : 416,
      audioSampleRateHz: 16000,
    },
    memoryBudget: {
      osReserveMb,
      safeWorkingBudgetMb,
      estimatedPeakWorkingMb: peakMb,
      headroomRemainingMb: roundDp(Math.max(0, safeWorkingBudgetMb - peakMb), 2),
      fits2Core8GbBudget: peakMb < safeWorkingBudgetMb,
      requestedFullModelFp32AdamMb: fullFp32Mb,
      fullBackboneOomGuardTriggered: fullFp32Mb > safeWorkingBudgetMb,
    },
  };
}

function trainCompactSoftmaxAdamW(rows, numClasses, { epochs = 14, lr = 0.045, seed = 2026 } = {}) {
  const n = rows.length;
  const dIn = rows[0]?.x?.length || 6;
  // Inisialisasi deterministik ringan LCG
  let s = seed >>> 0;
  const rand = () => {
    s = (1664525 * s + 1013904223) >>> 0;
    return ((s / 4294967296) - 0.5) * 0.25;
  };
  const W = Array.from({ length: numClasses }, () => Array.from({ length: dIn }, () => rand()));
  const b = new Array(numClasses).fill(0);
  const mW = W.map((r) => r.map(() => 0));
  const vW = W.map((r) => r.map(() => 0));
  const mb = new Array(numClasses).fill(0);
  const vb = new Array(numClasses).fill(0);

  const forwardAll = () => {
    let lossSum = 0;
    let hits = 0;
    for (const row of rows) {
      const logits = W.map((wRow, c) => wRow.reduce((acc, wj, j) => acc + wj * row.x[j], b[c]));
      const mx = Math.max(...logits);
      const ex = logits.map((v) => Math.exp(v - mx));
      const exSum = ex.reduce((a, c) => a + c, 0) || 1;
      const probs = ex.map((v) => v / exSum);
      const pred = probs.indexOf(Math.max(...probs));
      if (pred === row.y) hits += 1;
      lossSum += -Math.log(Math.max(1e-7, probs[row.y] || 1e-7));
    }
    return { loss: roundDp(lossSum / Math.max(1, n), 5), acc: roundDp(hits / Math.max(1, n), 4) };
  };

  const before = forwardAll();
  const lossCurve = [];
  let t = 0;
  let lastGradNorm = 0;

  for (let ep = 0; ep < epochs; ep += 1) {
    const lrNow = lr * (0.3 + 0.7 * 0.5 * (1 + Math.cos((Math.PI * ep) / Math.max(1, epochs))));
    const gW = W.map((r) => r.map(() => 0));
    const gb = new Array(numClasses).fill(0);

    for (const row of rows) {
      const logits = W.map((wRow, c) => wRow.reduce((acc, wj, j) => acc + wj * row.x[j], b[c]));
      const mx = Math.max(...logits);
      const ex = logits.map((v) => Math.exp(v - mx));
      const exSum = ex.reduce((a, c) => a + c, 0) || 1;
      const probs = ex.map((v) => v / exSum);
      for (let c = 0; c < numClasses; c += 1) {
        const err = (probs[c] - (c === row.y ? 1 : 0)) / Math.max(1, n);
        gb[c] += err;
        for (let j = 0; j < dIn; j += 1) gW[c][j] += err * row.x[j];
      }
    }

    let gn2 = 0;
    for (let c = 0; c < numClasses; c += 1) {
      gn2 += gb[c] * gb[c];
      for (let j = 0; j < dIn; j += 1) gn2 += gW[c][j] * gW[c][j];
    }
    const gn = Math.sqrt(gn2);
    lastGradNorm = roundDp(gn, 5);
    const clip = Math.min(1, 1.5 / Math.max(1e-6, gn));
    t += 1;

    for (let c = 0; c < numClasses; c += 1) {
      const gbc = gb[c] * clip + 1e-4 * b[c];
      mb[c] = 0.9 * mb[c] + 0.1 * gbc;
      vb[c] = 0.999 * vb[c] + 0.001 * gbc * gbc;
      b[c] -= lrNow * (mb[c] / (1 - 0.9 ** t)) / (Math.sqrt(vb[c] / (1 - 0.999 ** t)) + 1e-8);
      for (let j = 0; j < dIn; j += 1) {
        const gwc = gW[c][j] * clip + 1e-4 * W[c][j];
        mW[c][j] = 0.9 * mW[c][j] + 0.1 * gwc;
        vW[c][j] = 0.999 * vW[c][j] + 0.001 * gwc * gwc;
        W[c][j] -= lrNow * (mW[c][j] / (1 - 0.9 ** t)) / (Math.sqrt(vW[c][j] / (1 - 0.999 ** t)) + 1e-8);
      }
    }

    lossCurve.push(forwardAll().loss);
  }

  const after = forwardAll();
  const flatWeights = W.flat().concat(b).map((v) => roundDp(v, 5));
  return {
    engine: 'node-js-adamw-2core-8gb',
    trainableParams: flatWeights.length,
    epochs,
    sampleCount: n,
    lossBefore: before.loss,
    lossAfter: after.loss,
    accBefore: before.acc,
    accAfter: after.acc,
    lastGradNorm,
    lossCurve,
    flatWeights,
  };
}

function topicIndexFromTranscript(text = '') {
  const s = String(text || '').toLowerCase();
  if (/undang|hukum|pasal|pemilu|konstitusi|sidang|hak/.test(s)) return 3;
  if (/musik|lagu|humor|komedi|fantasi|gamelan|seni/.test(s)) return 2;
  if (/sains|fisika|kimia|robot|mesin|algoritma|teknologi|ai|sinyal|data/.test(s)) return 1;
  return 0;
}

function visionClassIndex(label = '') {
  const s = String(label || '').toLowerCase();
  if (/person|human|man|woman/.test(s)) return 0;
  if (/apple|banana|orange|fruit|mango|grape/.test(s)) return 1;
  if (/cat|dog|bird|plant|flower|fish/.test(s)) return 2;
  if (/background|\bbg\b/.test(s)) return 4;
  return 3;
}

export function ingestAndFinetune2Core8Gb({
  audioSamples = [],
  visionSamples = [],
  epochs = 14,
  executePythonSubprocess = false,
  requestedFullModelParamsM = 0,
  timeoutMs = 35000,
} = {}) {
  const budget = compute2Core8GbBudget({
    cpuCores: 2,
    ramMb: 8192,
    microBatchSize: 4,
    gradAccumSteps: 4,
    imgsz: 320,
    requestedFullModelParamsM,
  });

  if (Array.isArray(audioSamples)) {
    for (const s of audioSamples) {
      if (s && typeof s === 'object') {
        REALTIME_TRAINER_STATE.audioSamples.push(s);
        if (REALTIME_TRAINER_STATE.audioSamples.length > MAX_BUFFER_SAMPLES) REALTIME_TRAINER_STATE.audioSamples.shift();
      }
    }
  }
  if (Array.isArray(visionSamples)) {
    for (const v of visionSamples) {
      if (v && typeof v === 'object') {
        REALTIME_TRAINER_STATE.visionSamples.push(v);
        if (REALTIME_TRAINER_STATE.visionSamples.length > MAX_BUFFER_SAMPLES) REALTIME_TRAINER_STATE.visionSamples.shift();
      }
    }
  }

  const audioAnchors = [
    { transcript: 'laporan teknologi ai dan robotika industri', rms: 0.22, snrDb: 25, centroidHz: 2350, noiseEntropy: 0.24 },
    { transcript: 'penelitian fisika kuantum dan sinyal audio', rms: 0.23, snrDb: 26, centroidHz: 2450, noiseEntropy: 0.22 },
    { transcript: 'sidang paripurna undang undang dan hak hukum warga', rms: 0.2, snrDb: 21, centroidHz: 1720, noiseEntropy: 0.34 },
    { transcript: 'konser musik komedi dan cerita fantasi daerah', rms: 0.25, snrDb: 23, centroidHz: 1960, noiseEntropy: 0.29 },
    { transcript: 'wilujeng enjing punten pariksa kaayaan dinten ieu', rms: 0.18, snrDb: 22, centroidHz: 1620, noiseEntropy: 0.27 },
    { transcript: 'suara lingkungan bising perlu pengurangan derau wiener', rms: 0.13, snrDb: 13, centroidHz: 2200, noiseEntropy: 0.56 },
  ];
  const mergedAudio = [...REALTIME_TRAINER_STATE.audioSamples, ...audioAnchors].slice(-48);
  const audioTrainRows = mergedAudio.map((r) => {
    const t = String(r.transcript || r.text || '');
    const y = Number.isInteger(r.labelIdx) ? clamp(r.labelIdx, 0, 3) : topicIndexFromTranscript(t);
    const snr = clamp(Number(r.snrDb ?? 20), 0, 45);
    const rms = clamp(Number(r.rms ?? 0.18), 0, 1);
    const cent = clamp(Number(r.centroidHz ?? 1800) / 4000, 0, 1);
    const ent = clamp(Number(r.noiseEntropy ?? 0.35), 0, 1);
    return {
      x: [
        rms,
        snr / 45,
        cent,
        ent,
        y === 0 ? 1 : 0,
        y === 1 ? 1 : 0,
        y === 2 ? 1 : 0,
        y === 3 ? 1 : 0,
      ],
      y,
      snr,
      ent,
    };
  });

  const visionAnchors = [
    { class: 'person', score: 0.91, lumaMean: 118, lumaStd: 44, motionPct: 16, handNear: 1 },
    { class: 'apple', score: 0.78, lumaMean: 135, lumaStd: 48, motionPct: 8, handNear: 1 },
    { class: 'cat', score: 0.84, lumaMean: 106, lumaStd: 38, motionPct: 26, handNear: 0 },
    { class: 'chair', score: 0.64, lumaMean: 95, lumaStd: 35, motionPct: 3, handNear: 0 },
    { class: 'laptop', score: 0.88, lumaMean: 126, lumaStd: 49, motionPct: 9, handNear: 1 },
    { class: 'background', score: 0.23, lumaMean: 70, lumaStd: 18, motionPct: 1, handNear: 0 },
  ];
  const mergedVision = [...REALTIME_TRAINER_STATE.visionSamples, ...visionAnchors].slice(-48);
  const visionTrainRows = mergedVision.map((r) => {
    const y = Number.isInteger(r.classIdx) ? clamp(r.classIdx, 0, 4) : visionClassIndex(r.class || r.label);
    const score = clamp(Number(r.score ?? 0.65), 0.05, 1);
    const luma = clamp(Number(r.lumaMean ?? 112) / 255, 0, 1);
    const contrast = clamp(Number(r.lumaStd ?? 42) / 128, 0, 1);
    const motion = clamp(Number(r.motionPct ?? 12) / 100, 0, 1);
    const handNear = Number(r.handNear) > 0 ? 1 : 0;
    return {
      x: [score, luma, contrast, motion, handNear, y === 0 ? 1 : 0, y === 1 ? 1 : 0, y === 2 ? 1 : 0],
      y,
      contrast,
      motion,
    };
  });

  const safeEpochs = clamp(Math.round(Number(epochs) || 14), 4, 40);
  const audioJs = trainCompactSoftmaxAdamW(audioTrainRows, 4, { epochs: safeEpochs, lr: 0.05, seed: 2026 });
  const visionJs = trainCompactSoftmaxAdamW(visionTrainRows, 5, { epochs: safeEpochs, lr: 0.05, seed: 2027 });

  const avgNoiseEntropy = audioTrainRows.reduce((a, r) => a + r.ent, 0) / Math.max(1, audioTrainRows.length);
  const avgMotion = visionTrainRows.reduce((a, r) => a + r.motion, 0) / Math.max(1, visionTrainRows.length);
  const newAlpha = roundDp(clamp(1.15 + avgNoiseEntropy * 0.55, 1.05, 1.85), 3);
  const newGate = roundDp(clamp(0.26 + avgMotion * 0.14, 0.20, 0.48), 3);

  REALTIME_TRAINER_STATE.audioSteps += 1;
  REALTIME_TRAINER_STATE.visionSteps += 1;
  REALTIME_TRAINER_STATE.recommendedWienerAlpha = newAlpha;
  REALTIME_TRAINER_STATE.recommendedConfidenceGate = newGate;
  REALTIME_TRAINER_STATE.lastAudioMetrics = audioJs;
  REALTIME_TRAINER_STATE.lastVisionMetrics = visionJs;
  REALTIME_TRAINER_STATE.audioHeadWeights = audioJs.flatWeights.slice(0, 24);
  REALTIME_TRAINER_STATE.visionHeadWeights = visionJs.flatWeights.slice(0, 24);

  let pythonSubprocess = null;
  const pyExec = process.env.VERCEL ? null : (process.platform === 'win32' ? 'python' : 'python3');
  if (executePythonSubprocess && pyExec && fs.existsSync(PY_FINETUNE_SCRIPT)) {
    try {
      const stdout = execFileSync(
        pyExec,
        [PY_FINETUNE_SCRIPT, '--stdin-json'],
        {
          input: JSON.stringify({
            mode: 'both',
            epochs: safeEpochs,
            batchSize: 4,
            imgsz: 320,
            audioSamples: REALTIME_TRAINER_STATE.audioSamples.slice(-16),
            visionSamples: REALTIME_TRAINER_STATE.visionSamples.slice(-16),
            requestedFullModelParamsM,
          }),
          encoding: 'utf8',
          timeout: timeoutMs,
        }
      );
      pythonSubprocess = JSON.parse(stdout.trim());
    } catch (err) {
      pythonSubprocess = { ok: false, error: err?.message || 'python subprocess unavailable' };
    }
  }

  return {
    ok: true,
    runtime: 'node-2core-8gb-finetune',
    resourceBudget: budget,
    onlineState: {
      audioSteps: REALTIME_TRAINER_STATE.audioSteps,
      visionSteps: REALTIME_TRAINER_STATE.visionSteps,
      bufferedAudioSamples: REALTIME_TRAINER_STATE.audioSamples.length,
      bufferedVisionSamples: REALTIME_TRAINER_STATE.visionSamples.length,
      recommendedWienerAlpha: newAlpha,
      recommendedConfidenceGate: newGate,
    },
    audioFinetune: audioJs,
    objectDetectionFinetune: visionJs,
    pythonSubprocess,
  };
}

export function getRealtime2CoreTrainerStatus() {
  return {
    ok: true,
    resourceBudget: compute2Core8GbBudget(),
    onlineState: {
      audioSteps: REALTIME_TRAINER_STATE.audioSteps,
      visionSteps: REALTIME_TRAINER_STATE.visionSteps,
      bufferedAudioSamples: REALTIME_TRAINER_STATE.audioSamples.length,
      bufferedVisionSamples: REALTIME_TRAINER_STATE.visionSamples.length,
      recommendedWienerAlpha: REALTIME_TRAINER_STATE.recommendedWienerAlpha,
      recommendedConfidenceGate: REALTIME_TRAINER_STATE.recommendedConfidenceGate,
    },
    lastAudioMetrics: REALTIME_TRAINER_STATE.lastAudioMetrics,
    lastVisionMetrics: REALTIME_TRAINER_STATE.lastVisionMetrics,
  };
}
