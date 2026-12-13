// Modul Proses Data Train-Labelling Segmentasi (Di Belakang Layar)
// Menghubungkan:
//   1. Pre-Processing Deteksi Gambar YOLO Ultralytics (Gamma, CLAHE, LetterBox 640x640, poligon .txt)
//   2. Segmentasi Probabilistik (Softmax + Entropi Shannon + Confidence Margin)
//   3. Antrean Active-Learning (HUMAN_VERIFIED, AUTO_VERIFIED, NEEDS_REVIEW)
//   4. Stratified Split Train (80%) / Validation (20%) & Pelatihan Kalibrasi Kelas Segmentasi + Soft-Dice/mIoU
//   5. Audit Paritas melalui Jembatan Rust

import { computeYoloPreprocSpec } from '../cv/yoloPreproc.js';
import { computeProbabilisticSegmentationSummary, PROBABILISTIC_CLASSES as SEG_CLASS_NAMES } from './probabilisticSeg.js';
import { runRustBridge } from '../bridge/rustBridge.js';

const MAX_SEG_SAMPLES = 64;
const SEG_LABEL_STORE = {
  samples: [],
  totalIngested: 0,
  humanVerifiedCount: 0,
  autoVerifiedCount: 0,
  needsReviewCount: 0,
  latestTrainingReport: null,
};

function clamp(v, lo, hi) {
  return Math.max(lo, Math.min(hi, v));
}

function roundDp(v, dp = 4) {
  const f = 10 ** dp;
  return Math.round(v * f) / f;
}

const DEFAULT_SEG_ANCHORS = [
  { ratiosPct: { person: 26, hand: 10, fruit: 0, living: 0, object: 8, motion: 18 }, lumaMean: 118, lumaStd: 48, motionIntensity: 18, dominantTrue: 'person', trigger: 'anchor_person_hand' },
  { ratiosPct: { person: 12, hand: 18, fruit: 8, living: 0, object: 4, motion: 15 }, lumaMean: 124, lumaStd: 44, motionIntensity: 15, dominantTrue: 'hand', trigger: 'anchor_hand_fruit' },
  { ratiosPct: { person: 4, hand: 4, fruit: 24, living: 0, object: 6, motion: 10 }, lumaMean: 132, lumaStd: 52, motionIntensity: 10, dominantTrue: 'fruit', trigger: 'anchor_fruit' },
  { ratiosPct: { person: 8, hand: 2, fruit: 0, living: 22, object: 4, motion: 14 }, lumaMean: 104, lumaStd: 40, motionIntensity: 14, dominantTrue: 'living_other', trigger: 'anchor_living' },
  { ratiosPct: { person: 4, hand: 6, fruit: 0, living: 0, object: 28, motion: 12 }, lumaMean: 74, lumaStd: 28, motionIntensity: 12, dominantTrue: 'object_non_living', trigger: 'anchor_low_light_yolo' },
  { ratiosPct: { person: 6, hand: 4, fruit: 0, living: 0, object: 5, motion: 34 }, lumaMean: 115, lumaStd: 45, motionIntensity: 34, dominantTrue: 'motion_active', trigger: 'anchor_motion_burst' },
  { ratiosPct: { person: 2, hand: 1, fruit: 0, living: 0, object: 2, motion: 2 }, lumaMean: 122, lumaStd: 42, motionIntensity: 2, dominantTrue: 'background', trigger: 'anchor_static_bg' },
  { ratiosPct: { person: 18, hand: 14, fruit: 10, living: 0, object: 10, motion: 16 }, lumaMean: 82, lumaStd: 31, motionIntensity: 16, dominantTrue: 'person', trigger: 'anchor_dim_multi_obj' },
  { ratiosPct: { person: 6, hand: 16, fruit: 0, living: 0, object: 14, motion: 20 }, lumaMean: 140, lumaStd: 55, motionIntensity: 20, dominantTrue: 'motion_active', trigger: 'anchor_hand_tool' },
  { ratiosPct: { person: 3, hand: 5, fruit: 19, living: 0, object: 5, motion: 9 }, lumaMean: 110, lumaStd: 46, motionIntensity: 9, dominantTrue: 'fruit', trigger: 'anchor_fruit_preproc' },
];

function buildTargetDistribution(ratiosPct = {}, dominantOverride = null, entropy = 0.4) {
  const mapScores = {
    background: Math.max(0.05, (100 - ((ratiosPct.person || 0) + (ratiosPct.hand || 0) + (ratiosPct.fruit || 0) + (ratiosPct.living || 0) + (ratiosPct.object || 0) + (ratiosPct.motion || 0))) / 100),
    person: Math.max(0.01, (ratiosPct.person || 0) / 100),
    hand: Math.max(0.01, (ratiosPct.hand || 0) / 100),
    fruit: Math.max(0.01, (ratiosPct.fruit || 0) / 100),
    living_other: Math.max(0.01, (ratiosPct.living || 0) / 100),
    object_non_living: Math.max(0.01, (ratiosPct.object || 0) / 100),
    motion_active: Math.max(0.01, (ratiosPct.motion || 0) / 100),
  };

  if (dominantOverride && Object.prototype.hasOwnProperty.call(mapScores, dominantOverride)) {
    mapScores[dominantOverride] = Math.max(mapScores[dominantOverride], 0.55);
  }

  // Smooth label smoothing proporsional entropi agar model tahan terhadap noisy pseudo-labels
  const smoothEps = clamp(entropy * 0.08, 0.01, 0.08);
  const vec = SEG_CLASS_NAMES.map((cls) => mapScores[cls] + smoothEps);
  const sum = vec.reduce((a, b) => a + b, 0) || 1;
  return vec.map((v) => v / sum);
}

export function resetSegLabelStoreForTest() {
  SEG_LABEL_STORE.samples.length = 0;
  SEG_LABEL_STORE.totalIngested = 0;
  SEG_LABEL_STORE.humanVerifiedCount = 0;
  SEG_LABEL_STORE.autoVerifiedCount = 0;
  SEG_LABEL_STORE.needsReviewCount = 0;
  SEG_LABEL_STORE.latestTrainingReport = null;
}

// Memproses sampel kamera/deteksi melalui YOLO Preproc + ProbSeg -> Antrean Label Segmentasi
export function ingestSegmentationLabelSamples({
  samples = [],
  preprocMeta = null,
  detections = [],
  ratiosPct = {},
  manualLabels = null,
  confidenceThreshold = 0.28,
} = {}) {
  const inputList = Array.isArray(samples) && samples.length > 0
    ? samples
    : [{ ratiosPct, detections, preprocMeta, manualLabel: manualLabels?.[0] || null, trigger: 'realtime_capture' }];

  const ingested = [];
  for (const item of inputList.slice(0, 12)) {
    const r = item.ratiosPct || ratiosPct || {};
    const pm = item.preprocMeta || preprocMeta || {};
    const dets = Array.isArray(item.detections) ? item.detections : detections;

    const yoloPreproc = computeYoloPreprocSpec({
      lumaMean: pm.lumaMean ?? item.lumaMean ?? 116,
      lumaStd: pm.lumaStd ?? item.lumaStd ?? 42,
      width: pm.width || 640,
      height: pm.height || 480,
      detections: dets,
    });

    const motionVal = Number(item.motionIntensity ?? r.motion ?? 12);
    const probSeg = computeProbabilisticSegmentationSummary({
      ratiosPct: r,
      motionIntensity: motionVal,
      handCount: Number(r.hand || 0) > 0 ? 1 : 0,
    });

    const manualCls = item.manualLabel || (manualLabels && manualLabels[item.id]) || null;
    const isHumanVerified = Boolean(manualCls && SEG_CLASS_NAMES.includes(manualCls));
    const isAutoVerified =
      !isHumanVerified &&
      probSeg.confidenceMargin >= confidenceThreshold &&
      probSeg.normalizedEntropy <= 0.78 &&
      yoloPreproc.preprocQualityScore >= 52;

    const labelStatus = isHumanVerified
      ? 'HUMAN_VERIFIED'
      : (isAutoVerified ? 'AUTO_VERIFIED' : 'NEEDS_REVIEW');

    const dominantCls = isHumanVerified ? manualCls : (item.dominantTrue || probSeg.dominantClass);
    const targetDist = buildTargetDistribution(r, dominantCls, probSeg.normalizedEntropy);

    const record = {
      sampleId: `seg-${SEG_LABEL_STORE.totalIngested + 1}`,
      createdAt: new Date().toISOString(),
      trigger: item.trigger || 'realtime_capture',
      labelStatus,
      dominantClass: dominantCls,
      ratiosPct: r,
      yoloPreprocQuality: yoloPreproc.preprocQualityScore,
      contrastGain: yoloPreproc.illumination.contrastGain,
      yoloAnnotationsCount: yoloPreproc.calibratedDetections.length,
      yoloSegTxt: yoloPreproc.yoloSegTxt,
      normalizedEntropy: probSeg.normalizedEntropy,
      confidenceMargin: probSeg.confidenceMargin,
      posteriorVec: SEG_CLASS_NAMES.map((cls) => probSeg.classPosteriors[cls] ?? 0),
      targetDist,
    };

    if (SEG_LABEL_STORE.samples.length >= MAX_SEG_SAMPLES) {
      SEG_LABEL_STORE.samples.shift();
    }
    SEG_LABEL_STORE.samples.push(record);
    SEG_LABEL_STORE.totalIngested += 1;
    if (labelStatus === 'HUMAN_VERIFIED') SEG_LABEL_STORE.humanVerifiedCount += 1;
    else if (labelStatus === 'AUTO_VERIFIED') SEG_LABEL_STORE.autoVerifiedCount += 1;
    else SEG_LABEL_STORE.needsReviewCount += 1;

    ingested.push(record);
  }

  return {
    ingestedCount: ingested.length,
    storeSize: SEG_LABEL_STORE.samples.length,
    countsByStatus: {
      humanVerified: SEG_LABEL_STORE.humanVerifiedCount,
      autoVerified: SEG_LABEL_STORE.autoVerifiedCount,
      needsReview: SEG_LABEL_STORE.needsReviewCount,
    },
    latestSamples: ingested.map((s) => ({
      sampleId: s.sampleId,
      labelStatus: s.labelStatus,
      dominantClass: s.dominantClass,
      yoloPreprocQuality: s.yoloPreprocQuality,
      confidenceMargin: s.confidenceMargin,
    })),
  };
}

// Melatih & memvalidasi model kalibrasi segmentasi di atas dataset berlabel YOLO+ProbSeg
export function trainSegmentationLabelingPipeline({
  epochs = 20,
  learningRate = 0.08,
  seed = 42,
  rlRecommendedParams = null,
  preprocMeta = null,
} = {}) {
  const rlConfGate = clamp(Number(rlRecommendedParams?.optimalConfidenceGate ?? 0.28), 0.15, 0.6);
  const rlTempTarget = clamp(Number(rlRecommendedParams?.optimalSegTemperature ?? 1.05), 0.65, 1.5);
  const rlClaheClip = clamp(Number(rlRecommendedParams?.optimalClaheClip ?? 2.0), 1.4, 3.2);

  // Bangun korpus gabungan dari sampel riil + anchor seimbang agar 7 kelas terwakili
  const corpus = [...SEG_LABEL_STORE.samples];
  if (corpus.length < 12) {
    for (const anchor of DEFAULT_SEG_ANCHORS) {
      const yoloSpec = computeYoloPreprocSpec({
        lumaMean: anchor.lumaMean,
        lumaStd: anchor.lumaStd,
        claheClipLimit: rlClaheClip,
      });
      const probSeg = computeProbabilisticSegmentationSummary({
        ratiosPct: anchor.ratiosPct,
        motionIntensity: anchor.motionIntensity,
        handCount: anchor.ratiosPct.hand > 0 ? 1 : 0,
      });
      corpus.push({
        sampleId: `anchor-${corpus.length + 1}`,
        labelStatus: probSeg.confidenceMargin >= rlConfGate ? 'AUTO_VERIFIED' : 'NEEDS_REVIEW',
        dominantClass: anchor.dominantTrue,
        ratiosPct: anchor.ratiosPct,
        yoloPreprocQuality: yoloSpec.preprocQualityScore,
        contrastGain: yoloSpec.illumination.contrastGain,
        yoloSegTxt: '',
        normalizedEntropy: probSeg.normalizedEntropy,
        confidenceMargin: probSeg.confidenceMargin,
        posteriorVec: SEG_CLASS_NAMES.map((cls) => probSeg.classPosteriors[cls] ?? 0),
        targetDist: buildTargetDistribution(anchor.ratiosPct, anchor.dominantTrue, probSeg.normalizedEntropy),
      });
    }
  }

  const trainable = corpus.filter((s) => s.labelStatus !== 'NEEDS_REVIEW');
  const activeCorpus = trainable.length >= 5 ? trainable : corpus;

  // Stratified deterministik 80% Train / 20% Val
  const trainSet = [];
  const valSet = [];
  activeCorpus.forEach((sample, idx) => {
    if ((idx + (seed % 5)) % 5 === 0 && valSet.length < Math.max(2, Math.floor(activeCorpus.length * 0.25))) {
      valSet.push(sample);
    } else {
      trainSet.push(sample);
    }
  });
  if (valSet.length === 0 && trainSet.length > 2) {
    valSet.push(trainSet.pop());
  }

  // Parameter model kalibrasi segmentasi 7 kelas (scale + bias + temperature)
  const numCls = SEG_CLASS_NAMES.length;
  const classGain = new Array(numCls).fill(1.0);
  const classBias = new Array(numCls).fill(0.0);
  let learnedTemp = rlTempTarget;

  const predictProbs = (sample) => {
    const preprocBoost = clamp((sample.yoloPreprocQuality || 75) / 100, 0.7, 1.15);
    const logits = sample.posteriorVec.map((p, k) => {
      const baseLogit = Math.log(Math.max(1e-4, p)) * preprocBoost;
      return (baseLogit * classGain[k] + classBias[k]) / Math.max(0.5, learnedTemp);
    });
    const maxL = Math.max(...logits);
    const exps = logits.map((v) => Math.exp(clamp(v - maxL, -15, 15)));
    const sumExp = exps.reduce((a, b) => a + b, 0) || 1;
    return exps.map((e) => e / sumExp);
  };

  const evalSet = (subset) => {
    let ceLoss = 0;
    let diceSum = 0;
    let correct = 0;
    const tp = new Array(numCls).fill(0);
    const fp = new Array(numCls).fill(0);
    const fn = new Array(numCls).fill(0);

    for (const sample of subset) {
      const probs = predictProbs(sample);
      const target = sample.targetDist;
      const predClsIdx = probs.indexOf(Math.max(...probs));
      const trueClsIdx = SEG_CLASS_NAMES.includes(sample.dominantClass)
        ? SEG_CLASS_NAMES.indexOf(sample.dominantClass)
        : target.indexOf(Math.max(...target));

      if (predClsIdx === trueClsIdx) {
        correct += 1;
        tp[trueClsIdx] += 1;
      } else {
        fp[predClsIdx] += 1;
        fn[trueClsIdx] += 1;
      }

      let dotProd = 0;
      let sumP2 = 0;
      let sumT2 = 0;
      for (let k = 0; k < numCls; k += 1) {
        ceLoss -= target[k] * Math.log(Math.max(1e-6, probs[k]));
        dotProd += probs[k] * target[k];
        sumP2 += probs[k] * probs[k];
        sumT2 += target[k] * target[k];
      }
      const softDice = (2 * dotProd + 1e-4) / (sumP2 + sumT2 + 1e-4);
      diceSum += softDice;
    }

    const activeClasses = [];
    const perClassIoU = {};
    for (let k = 0; k < numCls; k += 1) {
      const denom = tp[k] + fp[k] + fn[k];
      if (denom > 0) {
        const iou = tp[k] / denom;
        perClassIoU[SEG_CLASS_NAMES[k]] = roundDp(iou, 4);
        activeClasses.push(iou);
      }
    }

    const n = Math.max(1, subset.length);
    return {
      ceLoss: roundDp(ceLoss / n, 4),
      meanDice: roundDp(diceSum / n, 4),
      pixelAccuracyPct: roundDp((correct / n) * 100, 2),
      meanIoU: roundDp(
        activeClasses.length > 0 ? activeClasses.reduce((a, b) => a + b, 0) / activeClasses.length : 0,
        4
      ),
      perClassIoU,
    };
  };

  const epochHistory = [];
  const totalEpochs = Math.max(5, Math.min(40, epochs));
  for (let ep = 1; ep <= totalEpochs; ep += 1) {
    const epLr = learningRate * (0.35 + 0.65 * 0.5 * (1 + Math.cos((Math.PI * (ep - 1)) / totalEpochs)));
    for (const sample of trainSet) {
      const probs = predictProbs(sample);
      const target = sample.targetDist;
      const sampleWeight = sample.labelStatus === 'HUMAN_VERIFIED' ? 1.3 : 1.0;

      for (let k = 0; k < numCls; k += 1) {
        const grad = (probs[k] - target[k]) * sampleWeight;
        classBias[k] = clamp(classBias[k] - epLr * grad, -2.5, 2.5);
        const logP = Math.log(Math.max(1e-4, sample.posteriorVec[k]));
        classGain[k] = clamp(classGain[k] - epLr * 0.25 * grad * logP, 0.65, 1.65);
      }
      // Regulasi suhu berdasarkan rasio entropi
      const entropyErr = (sample.normalizedEntropy || 0.4) - 0.35;
      learnedTemp = clamp(learnedTemp - epLr * 0.04 * entropyErr, 0.72, 1.35);
    }

    if (ep === 1 || ep === Math.ceil(totalEpochs / 2) || ep === totalEpochs) {
      const trEval = evalSet(trainSet);
      epochHistory.push({ epoch: ep, trainLoss: trEval.ceLoss, trainDice: trEval.meanDice, trainAccPct: trEval.pixelAccuracyPct });
    }
  }

  const finalTrain = evalSet(trainSet);
  const finalVal = evalSet(valSet);
  const yoloSpecGlobal = computeYoloPreprocSpec({
    lumaMean: preprocMeta?.lumaMean ?? 116,
    lumaStd: preprocMeta?.lumaStd ?? 42,
    claheClipLimit: rlClaheClip,
  });

  // Verifikasi paritas metrik pelatihan segmentasi via jembatan Rust
  const rustBridge = runRustBridge({
    mode: 'training_to_ai',
    features: [
      finalVal.pixelAccuracyPct,
      roundDp(finalVal.meanDice * 100, 2),
      roundDp(yoloSpecGlobal.preprocQualityScore, 2),
      roundDp((1 - rlConfGate) * 100, 2),
    ],
  });

  const sampleYoloTxt =
    corpus.find((s) => s.yoloSegTxt && s.yoloSegTxt.length > 0)?.yoloSegTxt ||
    '1 0.18 0.12 0.62 0.12 0.62 0.88 0.18 0.88\n5 0.68 0.42 0.89 0.42 0.89 0.74 0.68 0.74';

  const report = {
    pipeline: 'SegmentationTrainLabelling + UltralyticsYOLOPreproc + RLCalibration',
    hiddenFromUserViews: true,
    dataset: {
      totalSamples: corpus.length,
      trainCount: trainSet.length,
      valCount: valSet.length,
      humanVerified: SEG_LABEL_STORE.humanVerifiedCount,
      autoVerified: corpus.filter((s) => s.labelStatus === 'AUTO_VERIFIED').length,
      needsReviewQueue: corpus.filter((s) => s.labelStatus === 'NEEDS_REVIEW').length,
    },
    yoloPreprocessing: {
      engine: yoloSpecGlobal.engine,
      claheClipLimit: rlClaheClip,
      preprocQualityScore: yoloSpecGlobal.preprocQualityScore,
      letterbox: yoloSpecGlobal.letterbox,
    },
    rlAppliedParameters: {
      confidenceGate: roundDp(rlConfGate, 4),
      segTemperature: roundDp(learnedTemp, 4),
      claheClipLimit: roundDp(rlClaheClip, 3),
    },
    trainingMetrics: {
      epochs: totalEpochs,
      trainLoss: finalTrain.ceLoss,
      valLoss: finalVal.ceLoss,
      trainPixelAccuracyPct: finalTrain.pixelAccuracyPct,
      valPixelAccuracyPct: finalVal.pixelAccuracyPct,
      valMeanIoU: finalVal.meanIoU,
      valMeanDice: finalVal.meanDice,
      perClassIoU: finalVal.perClassIoU,
      learnedClassGains: classGain.map((v) => roundDp(v, 4)),
      epochHistory,
    },
    yoloExportFormat: {
      format: 'ultralytics-yolo-seg-txt',
      classes: SEG_CLASS_NAMES,
      sampleYoloTxt,
    },
    rustVerification: {
      rustVerified: rustBridge.rustVerified,
      executionEngine: rustBridge.executionEngine,
      bridgeDigest: rustBridge.bridgeDigest,
      verifiedScore: rustBridge.verifiedScore,
    },
  };

  SEG_LABEL_STORE.latestTrainingReport = report;
  return report;
}

export function getSegmentationLabelStoreSummary() {
  return {
    storeSize: SEG_LABEL_STORE.samples.length,
    totalIngested: SEG_LABEL_STORE.totalIngested,
    humanVerifiedCount: SEG_LABEL_STORE.humanVerifiedCount,
    autoVerifiedCount: SEG_LABEL_STORE.autoVerifiedCount,
    needsReviewCount: SEG_LABEL_STORE.needsReviewCount,
    latestTrainingReport: SEG_LABEL_STORE.latestTrainingReport,
  };
}
