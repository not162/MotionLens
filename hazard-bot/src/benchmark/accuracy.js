// Benchmark Akurasi Terukur untuk Segmentasi Semantik Deterministik (80x60), Taksonomi Objek, Skoring & Jembatan Rust-Python
import { runRustBridge } from '../bridge/rustBridge.js';
import { classifyObjectTaxonomy } from '../safety/taxonomy.js';

const SEG_W = 80;
const SEG_H = 60;

// Implementasi segmentasi piksel deterministik 80x60 yang identik dengan Web Worker klien
function runDeterministicSegmentationTestFrame({ prevFrameRgb, currFrameRgb, detections }) {
  const total = SEG_W * SEG_H;
  const grid = new Uint8Array(total); // 0=bg, 1=person, 3=fruit, 5=object_non_living, 6=motion_active

  if (prevFrameRgb && prevFrameRgb.length === currFrameRgb.length) {
    for (let i = 0; i < total; i += 1) {
      const p = i * 3;
      const delta =
        (Math.abs(currFrameRgb[p] - prevFrameRgb[p]) +
          Math.abs(currFrameRgb[p + 1] - prevFrameRgb[p + 1]) +
          Math.abs(currFrameRgb[p + 2] - prevFrameRgb[p + 2])) /
        3;
      if (delta >= 14) grid[i] = 6;
    }
  }

  for (const det of detections) {
    const [x0, y0, x1, y1, classId] = det;
    let bgR = 0, bgG = 0, bgB = 0, bgCnt = 0;
    for (let y = y0; y <= y1; y += 1) {
      for (let x = x0; x <= x1; x += 1) {
        if (y === y0 || y === y1 || x === x0 || x === x1) {
          const p = (y * SEG_W + x) * 3;
          bgR += currFrameRgb[p];
          bgG += currFrameRgb[p + 1];
          bgB += currFrameRgb[p + 2];
          bgCnt += 1;
        }
      }
    }
    const mr = bgCnt ? bgR / bgCnt : 0;
    const mg = bgCnt ? bgG / bgCnt : 0;
    const mb = bgCnt ? bgB / bgCnt : 0;
    const cx = (x0 + x1) * 0.5;
    const cy = (y0 + y1) * 0.5;
    const rx = Math.max(1, (x1 - x0) * 0.5);
    const ry = Math.max(1, (y1 - y0) * 0.5);

    for (let y = y0; y <= y1; y += 1) {
      for (let x = x0; x <= x1; x += 1) {
        const idx = y * SEG_W + x;
        const p = idx * 3;
        const colorDist = Math.hypot(currFrameRgb[p] - mr, currFrameRgb[p + 1] - mg, currFrameRgb[p + 2] - mb);
        const normDistSq = ((x - cx) / rx) ** 2 + ((y - cy) / ry) ** 2;
        if (colorDist >= 26 || normDistSq <= 0.48) {
          grid[idx] = classId;
        }
      }
    }
  }
  return grid;
}

function buildSyntheticScene({ rect, fgRgb, classId, shiftPrevX = 0 }) {
  const total = SEG_W * SEG_H;
  const curr = new Uint8Array(total * 3);
  const prev = new Uint8Array(total * 3);
  const gt = new Uint8Array(total);
  const [x0, y0, x1, y1] = rect;

  // Latar belakang seragam gelap (12, 18, 15)
  for (let i = 0; i < total; i += 1) {
    const p = i * 3;
    curr[p] = 12; curr[p + 1] = 18; curr[p + 2] = 15;
    prev[p] = 12; prev[p + 1] = 18; prev[p + 2] = 15;
  }

  for (let y = y0; y <= y1; y += 1) {
    for (let x = x0; x <= x1; x += 1) {
      const idx = y * SEG_W + x;
      const p = idx * 3;
      curr[p] = fgRgb[0]; curr[p + 1] = fgRgb[1]; curr[p + 2] = fgRgb[2];
      gt[idx] = classId;

      const px = x + shiftPrevX;
      if (px >= 0 && px < SEG_W) {
        const pidx = y * SEG_W + px;
        const pp = pidx * 3;
        prev[pp] = fgRgb[0]; prev[pp + 1] = fgRgb[1]; prev[pp + 2] = fgRgb[2];
      }
    }
  }

  // Padding 1 piksel di tepi bbox supaya cincin luar memotret warna latar belakang sebenarnya
  const bx0 = Math.max(0, x0 - 1);
  const by0 = Math.max(0, y0 - 1);
  const bx1 = Math.min(SEG_W - 1, x1 + 1);
  const by1 = Math.min(SEG_H - 1, y1 + 1);
  const pred = runDeterministicSegmentationTestFrame({
    prevFrameRgb: prev,
    currFrameRgb: curr,
    detections: [[bx0, by0, bx1, by1, classId]],
  });

  let correctPx = 0;
  let interPx = 0;
  let unionPx = 0;
  for (let i = 0; i < total; i += 1) {
    if (pred[i] === gt[i]) correctPx += 1;
    const isPredFg = pred[i] === classId;
    const isGtFg = gt[i] === classId;
    if (isPredFg && isGtFg) interPx += 1;
    if (isPredFg || isGtFg) unionPx += 1;
  }

  return {
    pixelAccuracyPct: Number(((correctPx / total) * 100).toFixed(2)),
    intersectionPx: interPx,
    unionPx,
    iou: unionPx > 0 ? Number((interPx / unionPx).toFixed(4)) : 1,
  };
}

export function runComprehensiveAccuracyBenchmark() {
  const t0 = performance.now();

  // 1. Uji Taksonomi Objek (Human/Person, Buah, Hidup Lain, Benda Mati)
  const taxonomyDataset = [
    { label: 'person', expectedGroup: 'person', expectedLiving: true },
    { label: 'banana', expectedGroup: 'fruit', expectedLiving: true },
    { label: 'Granny Smith, apple', expectedGroup: 'fruit', expectedLiving: true },
    { label: 'cat', expectedGroup: 'living_other', expectedLiving: true },
    { label: 'potted plant', expectedGroup: 'living_other', expectedLiving: true },
    { label: 'ballpoint, ballpoint pen', expectedGroup: 'object_non_living', expectedLiving: false },
    { label: 'laptop', expectedGroup: 'object_non_living', expectedLiving: false },
    { label: 'bottle', expectedGroup: 'object_non_living', expectedLiving: false },
  ];

  let taxCorrect = 0;
  let tp = 0;
  let fp = 0;
  let fn = 0;
  for (const row of taxonomyDataset) {
    const res = classifyObjectTaxonomy(row.label);
    const groupMatch = res.group === row.expectedGroup;
    const livingMatch = res.isLiving === row.expectedLiving;
    if (groupMatch && livingMatch) {
      taxCorrect += 1;
      tp += 1;
    } else {
      fp += 1;
      fn += 1;
    }
  }

  // 2. Uji Segmentasi Semantik Deterministik 80x60 pada 3 adegan sintetis berlabel ground-truth
  const segCases = [
    buildSyntheticScene({ rect: [20, 12, 42, 48], fgRgb: [220, 175, 145], classId: 1, shiftPrevX: 0 }),
    buildSyntheticScene({ rect: [48, 22, 62, 36], fgRgb: [240, 100, 35], classId: 3, shiftPrevX: 0 }),
    buildSyntheticScene({ rect: [10, 30, 32, 46], fgRgb: [165, 85, 240], classId: 5, shiftPrevX: 6 }),
  ];

  // 3. Uji Skoring & Paritas Jembatan Python -> Rust -> Training -> CV
  const sampleMotionPairs = [
    { pythonMetrics: { activity: 58.0, smoothness: 86.0, frames: 40, mean_flow_magnitude: 2.9 }, uniqueClassesCount: 3, handRatioPct: 75 },
    { pythonMetrics: { activity: 22.0, smoothness: 94.0, frames: 30, mean_flow_magnitude: 1.1 }, uniqueClassesCount: 2, handRatioPct: 40 },
    { pythonMetrics: { activity: 84.0, smoothness: 68.0, frames: 60, mean_flow_magnitude: 4.2 }, uniqueClassesCount: 5, handRatioPct: 90 },
  ];

  const rustCases = sampleMotionPairs.map((pair, idx) => {
    const pyBridge = runRustBridge({ mode: 'python_to_training', ...pair });
    const cvBridge = runRustBridge({
      mode: 'cv_to_scoring',
      cvTelemetry: {
        f: pyBridge.validatedFeatures,
        handSpeedNormPerFrame: 0.015,
      },
    });
    const seg = segCases[idx];
    return {
      predictedScore: cvBridge.score,
      expectedScore: pyBridge.calibratedScore,
      truePositives: idx === 0 ? taxCorrect : 0,
      falsePositives: idx === 0 ? fp : 0,
      falseNegatives: idx === 0 ? fn : 0,
      intersectionPx: seg.intersectionPx,
      unionPx: seg.unionPx,
    };
  });

  const rustBench = runRustBridge({ mode: 'accuracy_benchmark', cases: rustCases });
  const meanPixelAcc = Number(
    (segCases.reduce((acc, s) => acc + s.pixelAccuracyPct, 0) / segCases.length).toFixed(2)
  );

  return {
    benchmarkVersion: 'motionlens-accuracy-v1',
    deterministicMethodNote:
      'Metrik dihitung langsung terhadap ground-truth sintetis tanpa estimasi acak (pixel accuracy, IoU, MAE skor, Precision/Recall/F1 taksonomi).',
    wallTimeMs: Number((performance.now() - t0).toFixed(3)),
    taxonomy: {
      totalSamples: taxonomyDataset.length,
      exactMatches: taxCorrect,
      accuracyPct: Number(((taxCorrect / taxonomyDataset.length) * 100).toFixed(2)),
    },
    segmentation: {
      gridResolution: `${SEG_W}x${SEG_H}`,
      meanPixelAccuracyPct: meanPixelAcc,
      meanIoU: rustBench.meanIoU,
      scenes: segCases,
    },
    scoringAndCrossBridgeParity: {
      rustExecutionEngine: rustBench.executionEngine,
      scoreMae: rustBench.scoreMae,
      scoreRmse: rustBench.scoreRmse,
      precision: rustBench.precision,
      recall: rustBench.recall,
      f1Score: rustBench.f1Score,
    },
  };
}
