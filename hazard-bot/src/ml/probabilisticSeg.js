// Arsitektur Segmentasi Semantik Probabilistik (berjalan di belakang layar)
// Menghitung distribusi posterior Softmax atas kelas semantik, entropi Shannon (ketidakpastian),
// margin kepercayaan Top-2, dan bobot reliabilitas sampel untuk kalibrasi pre-train/train/post-train.

export const PROBABILISTIC_CLASSES = [
  'background',
  'person',
  'hand',
  'fruit',
  'living_other',
  'object_non_living',
  'motion_active',
];

function clamp(v, lo, hi) {
  return Math.max(lo, Math.min(hi, v));
}

export function softmaxLogits(logits, temperature = 1.0) {
  const tau = Math.max(0.15, Number(temperature) || 1.0);
  const scaled = logits.map((z) => z / tau);
  const maxZ = Math.max(...scaled);
  const exps = scaled.map((s) => Math.exp(clamp(s - maxZ, -25, 25)));
  const sumExp = exps.reduce((a, b) => a + b, 0) || 1;
  return exps.map((e) => e / sumExp);
}

// Menghitung entropi prediktif ternormalisasi [0..1] dan margin kepercayaan puncak posterior
export function computeUncertaintyMetrics(probs) {
  const numClasses = probs.length || 7;
  const maxEntropy = Math.log(numClasses);
  let entropy = 0;
  for (let i = 0; i < numClasses; i += 1) {
    const p = Math.max(1e-9, Number(probs[i]) || 0);
    entropy -= p * Math.log(p);
  }
  const normalizedEntropy = clamp(entropy / maxEntropy, 0, 1);

  const sorted = [...probs].sort((a, b) => b - a);
  const confidenceMargin = clamp((sorted[0] || 0) - (sorted[1] || 0), 0, 1);
  const reliabilityWeight = clamp(1.0 - 0.65 * normalizedEntropy, 0.25, 1.0);

  return {
    normalizedEntropy: Number(normalizedEntropy.toFixed(4)),
    confidenceMargin: Number(confidenceMargin.toFixed(4)),
    reliabilityWeight: Number(reliabilityWeight.toFixed(4)),
  };
}

// Mengagregasi observasi segmentasi probabilistik dari batch rasio piksel/fitur kamera real-time
export function computeProbabilisticSegmentationSummary({
  ratiosPct = {},
  motionIntensity = 0,
  handCount = 0,
  objectCounts = {},
  temperature = 1.15,
} = {}) {
  const fgPerson = clamp(Number(ratiosPct.person ?? 0) / 100, 0, 1);
  const fgHand = clamp(Number(ratiosPct.hand ?? 0) / 100, 0, 1);
  const fgFruit = clamp(Number(ratiosPct.fruit ?? 0) / 100, 0, 1);
  const fgLiving = clamp(Number(ratiosPct.living ?? 0) / 100, 0, 1);
  const fgObject = clamp(Number(ratiosPct.object ?? 0) / 100, 0, 1);
  const fgMotion = clamp(Math.max(Number(ratiosPct.motion ?? 0), Number(motionIntensity) || 0) / 100, 0, 1);
  const fgSum = clamp(fgPerson + fgHand + fgFruit + fgLiving + fgObject + fgMotion, 0, 1);
  const bgFraction = clamp(1.0 - fgSum, 0.05, 1.0);

  // Energi / log-likelihood per kelas memadukan bukti piksel, jumlah objek, & gerak
  const logits = [
    Math.log(bgFraction + 0.05) * 1.4,
    Math.log(fgPerson + 0.02 + (objectCounts.person ? 0.12 : 0)) * 1.6,
    Math.log(fgHand + 0.02 + Math.min(2, handCount) * 0.09) * 1.6,
    Math.log(fgFruit + 0.015 + (objectCounts.fruit ? 0.14 : 0)) * 1.5,
    Math.log(fgLiving + 0.015 + (objectCounts.livingOther ? 0.12 : 0)) * 1.5,
    Math.log(fgObject + 0.02 + (objectCounts.nonLiving ? 0.12 : 0)) * 1.6,
    Math.log(fgMotion + 0.02) * 1.35,
  ];

  const probs = softmaxLogits(logits, temperature);
  const uncertainty = computeUncertaintyMetrics(probs);
  const posteriorMap = {};
  PROBABILISTIC_CLASSES.forEach((clsName, idx) => {
    posteriorMap[clsName] = Number(probs[idx].toFixed(4));
  });

  const dominantIdx = probs.indexOf(Math.max(...probs));

  return {
    architecture: 'probabilistic_softmax_crf_energy',
    temperature: Number(temperature.toFixed(3)),
    dominantClass: PROBABILISTIC_CLASSES[dominantIdx] || 'background',
    classPosteriors: posteriorMap,
    ...uncertainty,
  };
}

export function summarizeCaptureBatch(captureDataset = []) {
  if (!Array.isArray(captureDataset) || captureDataset.length === 0) {
    return {
      capturedSamples: 0,
      meanEntropy: 0.45,
      meanReliabilityWeight: 0.71,
      meanConfidenceMargin: 0.25,
    };
  }

  let entSum = 0;
  let relSum = 0;
  let marginSum = 0;
  for (const item of captureDataset) {
    const ent = Number(item?.entropy ?? item?.uncertainty?.normalizedEntropy ?? 0.45);
    const rel = Number(item?.reliabilityWeight ?? clamp(1 - 0.65 * ent, 0.25, 1));
    const margin = Number(item?.confidenceMargin ?? 0.25);
    entSum += ent;
    relSum += rel;
    marginSum += margin;
  }
  const n = captureDataset.length;
  return {
    capturedSamples: n,
    meanEntropy: Number((entSum / n).toFixed(4)),
    meanReliabilityWeight: Number((relSum / n).toFixed(4)),
    meanConfidenceMargin: Number((marginSum / n).toFixed(4)),
  };
}
