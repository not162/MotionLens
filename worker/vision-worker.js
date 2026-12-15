// Web Worker Visi Komputer MotionLens
// Menjalankan inferensi TF.js (COCO-SSD & MobileNet), segmentasi semantik deterministik 80x60,
// segmentasi probabilistik (Softmax + entropi Shannon), bridge CV->Scoring Rust-spec, dan caching model di latar belakang.

'use strict';

const MODEL_CACHE_NAME = 'motionlens-model-cache-v1';
const CACHE_URL_PATTERN = /(tfhub\.dev|storage\.googleapis\.com|kaggle\.com|cdn\.jsdelivr\.net|model\.json|\.bin$|weights_manifest)/i;

const cacheStats = {
  cacheHits: 0,
  cacheMisses: 0,
  cacheStorageAvailable: typeof self.caches !== 'undefined',
  indexedDbAvailable: typeof self.indexedDB !== 'undefined',
  loadedFromCache: false,
  backend: 'unknown',
  loadTimeMs: 0,
};

// Interceptor fetch agar bobot model TensorFlow.js disimpan di Cache Storage browser secara otomatis
(function installModelCacheInterceptor() {
  if (typeof self.fetch !== 'function' || typeof self.caches === 'undefined') return;
  const nativeFetch = self.fetch.bind(self);

  self.fetch = async (input, init) => {
    const reqUrl = typeof input === 'string' ? input : (input && input.url) || '';
    const method = (init && init.method) || (input && input.method) || 'GET';
    if (method.toUpperCase() !== 'GET' || !CACHE_URL_PATTERN.test(reqUrl)) {
      return nativeFetch(input, init);
    }

    try {
      const cache = await self.caches.open(MODEL_CACHE_NAME);
      const cached = await cache.match(reqUrl);
      if (cached) {
        cacheStats.cacheHits += 1;
        cacheStats.loadedFromCache = true;
        return cached;
      }

      const networkResponse = await nativeFetch(input, init);
      cacheStats.cacheMisses += 1;
      if (networkResponse && networkResponse.ok && networkResponse.status === 200 && networkResponse.type !== 'opaque') {
        try {
          await cache.put(reqUrl, networkResponse.clone());
        } catch {}
      }
      return networkResponse;
    } catch {
      return nativeFetch(input, init);
    }
  };
})();

importScripts(
  'https://cdn.jsdelivr.net/npm/@tensorflow/tfjs@4.22.0/dist/tf.min.js',
  'https://cdn.jsdelivr.net/npm/@tensorflow-models/coco-ssd@2.2.3/dist/coco-ssd.min.js',
  'https://cdn.jsdelivr.net/npm/@tensorflow-models/mobilenet@2.1.1/dist/mobilenet.min.js'
);

const SEG_WIDTH = 80;
const SEG_HEIGHT = 60;
const SEMANTIC_CLASSES = {
  background: { id: 0, rgba: [15, 23, 42, 0] },
  person: { id: 1, rgba: [34, 197, 94, 96] },
  hand: { id: 2, rgba: [234, 179, 8, 115] },
  fruit: { id: 3, rgba: [249, 115, 22, 115] },
  living_other: { id: 4, rgba: [6, 182, 212, 110] },
  object_non_living: { id: 5, rgba: [168, 85, 247, 115] },
  motion_active: { id: 6, rgba: [239, 68, 68, 88] },
};
const SEMANTIC_BY_ID = [
  SEMANTIC_CLASSES.background,
  SEMANTIC_CLASSES.person,
  SEMANTIC_CLASSES.hand,
  SEMANTIC_CLASSES.fruit,
  SEMANTIC_CLASSES.living_other,
  SEMANTIC_CLASSES.object_non_living,
  SEMANTIC_CLASSES.motion_active,
];
const HAND_FALLBACK_CONNECTIONS = [
  [0, 1], [1, 2], [2, 3], [3, 4],
  [0, 5], [5, 6], [6, 7], [7, 8],
  [5, 9], [9, 10], [10, 11], [11, 12],
  [9, 13], [13, 14], [14, 15], [15, 16],
  [13, 17], [0, 17], [17, 18], [18, 19], [19, 20],
];

const PERSON_TERMS = new Set(['person', 'human', 'man', 'woman', 'child', 'boy', 'girl']);
const FRUIT_TERMS = new Set([
  'apple', 'banana', 'orange', 'strawberry', 'pineapple', 'lemon', 'fig',
  'pomegranate', 'custard apple', 'jackfruit', 'granny smith', 'grape',
  'mango', 'watermelon', 'papaya', 'coconut', 'durian', 'avocado', 'lime',
  'pear', 'peach', 'plum', 'cherry', 'kiwi', 'melon',
]);
const LIVING_OTHER_TERMS = new Set([
  'bird', 'cat', 'dog', 'horse', 'sheep', 'cow', 'elephant', 'bear',
  'zebra', 'giraffe', 'potted plant', 'plant', 'flower', 'daisy', 'rose',
  'sunflower', 'tree', 'fish', 'goldfish', 'butterfly', 'bee', 'rabbit',
  'hamster', 'turtle', 'frog', 'chicken', 'duck', 'deer', 'monkey',
  'squirrel', 'hen', 'cock', 'leaf',
]);

function classifyObjectTaxonomy(rawLabel) {
  const normalized = String(rawLabel || '').trim().toLowerCase();
  const parts = normalized.split(',').map((p) => p.trim()).filter(Boolean);
  const matches = (set) => {
    if (set.has(normalized)) return true;
    for (const part of parts) {
      if (set.has(part)) return true;
      for (const term of set) {
        if (part.split(/\s+/).includes(term)) return true;
      }
    }
    return false;
  };
  if (matches(PERSON_TERMS)) return { group: 'person', isPerson: true };
  if (matches(FRUIT_TERMS)) return { group: 'fruit', isPerson: false };
  if (matches(LIVING_OTHER_TERMS)) return { group: 'living_other', isPerson: false };
  return { group: 'object_non_living', isPerson: false };
}

let objectModel = null;
let mobileNetModel = null;
let modelsLoaded = false;

let frameCanvas = null;
let frameCtx = null;
let preprocCanvas = null;
let preprocCtx = null;
let segCanvas = null;
let segCtx = null;
let handCropCanvas = null;
let handCropCtx = null;

if (typeof OffscreenCanvas !== 'undefined') {
  frameCanvas = new OffscreenCanvas(320, 240);
  frameCtx = frameCanvas.getContext('2d');
  preprocCanvas = new OffscreenCanvas(320, 240);
  preprocCtx = preprocCanvas.getContext('2d');
  segCanvas = new OffscreenCanvas(SEG_WIDTH, SEG_HEIGHT);
  segCtx = segCanvas.getContext('2d', { willReadFrequently: true });
  handCropCanvas = new OffscreenCanvas(224, 224);
  handCropCtx = handCropCanvas.getContext('2d');
}

const segGrid = new Uint8Array(SEG_WIDTH * SEG_HEIGHT);
let prevSegPixels = null;
let latestDetections = [];
let latestSecondary = [];
const secondaryZoneMap = new Map();
let secondaryScanCursor = 0;
let isDetectingObj = false;
let isDetectingCrop = false;

// Deep Learning Appearance Embedding + Pattern Tracker Lintas Frame
const deepPatternTracks = new Map();
let nextTrackId = 1;
let latestDeepPatternStats = {
  trackedCount: 0,
  recoveredCount: 0,
  dlEmbeddingsActive: false,
  softNmsSuppressed: 0,
  avgTrackStability: 0,
  cooccurrencePatterns: [],
};

function computeBoxIoU(a, b) {
  const ax1 = a[0] || 0, ay1 = a[1] || 0, aw = Math.max(1e-4, a[2] || 0), ah = Math.max(1e-4, a[3] || 0);
  const bx1 = b[0] || 0, by1 = b[1] || 0, bw = Math.max(1e-4, b[2] || 0), bh = Math.max(1e-4, b[3] || 0);
  const ix1 = Math.max(ax1, bx1), iy1 = Math.max(ay1, by1);
  const ix2 = Math.min(ax1 + aw, bx1 + bw), iy2 = Math.min(ay1 + ah, by1 + bh);
  const inter = Math.max(0, ix2 - ix1) * Math.max(0, iy2 - iy1);
  return inter / Math.max(1e-6, aw * ah + bw * bh - inter);
}

function cosineSim(a, b) {
  if (!a || !b || a.length !== b.length) return 0;
  let dot = 0, na = 0, nb = 0;
  for (let i = 0; i < a.length; i += 1) {
    dot += a[i] * b[i];
    na += a[i] * a[i];
    nb += b[i] * b[i];
  }
  const d = Math.sqrt(na) * Math.sqrt(nb);
  return d > 1e-8 ? dot / d : 0;
}

// Ekstraksi 32-dimensi Deep Embedding dari layer konvolusi MobileNet + normalisasi L2 (bebas kebocoran tensor)
function extractDeepCropDescriptor(sourceCanvas, bbox, allowMobileNetInfer = false) {
  if (!handCropCtx || !sourceCanvas) return null;
  const [bx, by, bw, bh] = bbox || [0, 0, 0, 0];
  if (bw < 12 || bh < 12) return null;
  const sx = Math.max(0, Math.min(sourceCanvas.width - 8, bx));
  const sy = Math.max(0, Math.min(sourceCanvas.height - 8, by));
  const sw = Math.max(8, Math.min(sourceCanvas.width - sx, bw));
  const sh = Math.max(8, Math.min(sourceCanvas.height - sy, bh));

  handCropCtx.clearRect(0, 0, 224, 224);
  handCropCtx.drawImage(sourceCanvas, sx, sy, sw, sh, 0, 0, 224, 224);

  if (allowMobileNetInfer && mobileNetModel && typeof mobileNetModel.infer === 'function' && self.tf) {
    let embTensor = null;
    try {
      embTensor = mobileNetModel.infer(handCropCanvas, true);
      const raw = embTensor.dataSync();
      const dim = 32;
      const pooled = new Float32Array(dim);
      const bucket = Math.max(1, Math.floor(raw.length / dim));
      for (let i = 0; i < dim; i += 1) {
        let sum = 0;
        for (let k = 0; k < bucket && i * bucket + k < raw.length; k += 1) {
          sum += raw[i * bucket + k];
        }
        pooled[i] = sum / bucket;
      }
      let normSq = 0;
      for (let i = 0; i < dim; i += 1) normSq += pooled[i] * pooled[i];
      const norm = Math.sqrt(normSq) || 1;
      for (let i = 0; i < dim; i += 1) pooled[i] /= norm;
      return pooled;
    } catch {
      return null;
    } finally {
      if (embTensor && typeof embTensor.dispose === 'function') {
        embTensor.dispose();
      }
    }
  }
  return null;
}

function refineDetectionsWithDeepPatternTracker(rawPreds, sourceCanvas, srcW, srcH, handLandmarks, allowEmbed) {
  const list = Array.isArray(rawPreds) ? rawPreds : [];
  const handCenters = (handLandmarks || []).map((pts) => {
    let sx = 0, sy = 0;
    for (const p of pts) {
      sx += p.x * srcW;
      sy += p.y * srcH;
    }
    const n = Math.max(1, pts.length);
    return { x: sx / n, y: sy / n };
  });

  // Deduplikasi awal (class-aware Soft-NMS)
  const sorted = [...list].sort((a, b) => (b.score || 0) - (a.score || 0));
  const nmsList = [];
  let suppressed = 0;
  for (const cand of sorted) {
    const dup = nmsList.some(
      (prev) =>
        String(prev.class || '').toLowerCase() === String(cand.class || '').toLowerCase() &&
        computeBoxIoU(prev.bbox || [0, 0, 1, 1], cand.bbox || [0, 0, 1, 1]) > 0.54
    );
    if (dup) suppressed += 1;
    else nmsList.push(cand);
  }

  // Prediksi posisi tracker lintas frame sebelum pencocokan
  for (const tr of deepPatternTracks.values()) {
    tr.predBox = [
      Math.max(0, Math.min(srcW - 8, tr.bbox[0] + tr.vx)),
      Math.max(0, Math.min(srcH - 8, tr.bbox[1] + tr.vy)),
      tr.bbox[2],
      tr.bbox[3],
    ];
    tr.matchedThisCycle = false;
  }

  const enhanced = [];
  let dlUsedCount = 0;

  nmsList.slice(0, 25).forEach((det, idx) => {
    const bbox = det.bbox || [0, 0, 0, 0];
    const clsName = String(det.class || 'object');
    const clsLower = clsName.toLowerCase();
    const shouldInferEmb = allowEmbed && idx < 2;
    const emb = extractDeepCropDescriptor(sourceCanvas, bbox, shouldInferEmb);
    if (emb) dlUsedCount += 1;

    let bestTrack = null;
    let bestMatchScore = 0.24;
    for (const tr of deepPatternTracks.values()) {
      if (tr.matchedThisCycle) continue;
      const iou = computeBoxIoU(tr.predBox || tr.bbox, bbox);
      const clsMatch = tr.classLower === clsLower ? 1 : 0;
      const appSim = emb && tr.emb ? Math.max(0, cosineSim(emb, tr.emb)) : (clsMatch ? 0.5 : 0.0);
      const combined = 0.56 * iou + 0.29 * appSim + 0.15 * clsMatch;
      if (combined > bestMatchScore && (iou > 0.15 || appSim > 0.72)) {
        bestMatchScore = combined;
        bestTrack = tr;
      }
    }

    const cx = bbox[0] + bbox[2] * 0.5;
    const cy = bbox[1] + bbox[3] * 0.5;
    const nearHand = handCenters.some(
      (hc) => Math.hypot(hc.x - cx, hc.y - cy) < Math.max(srcW, srcH) * 0.24
    );

    let trackObj;
    if (bestTrack) {
      bestTrack.matchedThisCycle = true;
      const prevCx = bestTrack.bbox[0] + bestTrack.bbox[2] * 0.5;
      const prevCy = bestTrack.bbox[1] + bestTrack.bbox[3] * 0.5;
      const prevArea = Math.max(1, bestTrack.bbox[2] * bestTrack.bbox[3]);
      const curArea = Math.max(1, bbox[2] * bbox[3]);

      bestTrack.vx = 0.6 * bestTrack.vx + 0.4 * (cx - prevCx);
      bestTrack.vy = 0.6 * bestTrack.vy + 0.4 * (cy - prevCy);
      bestTrack.areaDelta = (curArea - prevArea) / prevArea;
      bestTrack.bbox = [...bbox];
      bestTrack.hits += 1;
      bestTrack.misses = 0;
      if (emb) {
        if (!bestTrack.emb) bestTrack.emb = emb;
        else {
          for (let i = 0; i < emb.length; i += 1) bestTrack.emb[i] = 0.7 * bestTrack.emb[i] + 0.3 * emb[i];
        }
      }
      trackObj = bestTrack;
    } else {
      const id = nextTrackId++;
      trackObj = {
        id,
        class: clsName,
        classLower: clsLower,
        bbox: [...bbox],
        vx: 0,
        vy: 0,
        areaDelta: 0,
        hits: 1,
        misses: 0,
        emb,
        matchedThisCycle: true,
      };
      if (deepPatternTracks.size >= 24) {
        const oldestKey = deepPatternTracks.keys().next().value;
        deepPatternTracks.delete(oldestKey);
      }
      deepPatternTracks.set(id, trackObj);
    }

    const speedPx = Math.hypot(trackObj.vx, trackObj.vy);
    let patternTag = 'Stabil';
    if (nearHand && clsLower !== 'person') patternTag = 'Dalam Genggaman';
    else if (trackObj.areaDelta > 0.12) patternTag = 'Mendekat';
    else if (speedPx > 8.5) patternTag = 'Bergerak Cepat';

    const temporalBoost = Math.min(0.10, (trackObj.hits - 1) * 0.025) + (nearHand ? 0.045 : 0);
    const boostedScore = Math.min(0.99, Math.max(0.22, (det.score || 0.5) + temporalBoost));

    enhanced.push({
      ...det,
      score: boostedScore,
      rawScore: det.score || 0.5,
      trackId: trackObj.id,
      hits: trackObj.hits,
      nearHand,
      recoveredByPattern: false,
      patternTag,
    });
  });

  // Pemulihan kilasan/oklusi lintas frame melalui prediktor kecepatan & Deep Re-ID track
  let recoveredCount = 0;
  for (const [tid, tr] of deepPatternTracks.entries()) {
    if (tr.matchedThisCycle) continue;
    tr.misses += 1;
    if (tr.hits >= 2 && tr.misses <= 3) {
      const recBox = tr.predBox || tr.bbox;
      const decayedScore = Math.max(0.26, 0.58 * Math.pow(0.86, tr.misses));
      tr.bbox = [...recBox];
      recoveredCount += 1;
      enhanced.push({
        bbox: recBox,
        class: tr.class,
        score: Number(decayedScore.toFixed(3)),
        trackId: tr.id,
        hits: tr.hits,
        nearHand: false,
        recoveredByPattern: true,
        patternTag: 'Terpulihkan Pola',
      });
    } else if (tr.misses > 4) {
      deepPatternTracks.delete(tid);
    }
  }

  const cooccur = [];
  const hasPerson = enhanced.some((d) => String(d.class || '').toLowerCase() === 'person');
  if (hasPerson && handCenters.length > 0) cooccur.push('PERSON_HAND_INTERACTION');
  if (enhanced.some((d) => d.nearHand)) cooccur.push('HAND_OBJECT_MANIPULATION');
  if (enhanced.length >= 3) cooccur.push('MULTI_OBJECT_DENSE_SCENE');

  const avgStability =
    enhanced.reduce((acc, d) => acc + Math.min(1, (d.hits || 1) / 5), 0) / Math.max(1, enhanced.length);

  latestDeepPatternStats = {
    trackedCount: deepPatternTracks.size,
    recoveredCount,
    dlEmbeddingsActive: dlUsedCount > 0 || Array.from(deepPatternTracks.values()).some((t) => Boolean(t.emb)),
    softNmsSuppressed: suppressed,
    avgTrackStability: Number(avgStability.toFixed(3)),
    cooccurrencePatterns: cooccur,
    topTrackedPatterns: enhanced.slice(0, 6).map((d) => ({
      trackId: d.trackId,
      class: d.class,
      patternTag: d.patternTag,
      score: Number((d.score || 0).toFixed(3)),
      recoveredByPattern: Boolean(d.recoveredByPattern),
    })),
  };

  return enhanced;
}

async function initWorkerModels() {
  const t0 = performance.now();
  try {
    if (typeof OffscreenCanvas !== 'undefined') {
      try {
        await self.tf.setBackend('webgl');
      } catch {
        await self.tf.setBackend('cpu');
      }
    } else {
      await self.tf.setBackend('cpu');
    }
    await self.tf.ready();
    cacheStats.backend = self.tf.getBackend() || 'cpu';

    const [loadedCoco, loadedMobile] = await Promise.all([
      self.cocoSsd.load({ base: 'lite_mobilenet_v2' }),
      self.mobilenet.load({ version: 2, alpha: 0.5 }),
    ]);

    objectModel = loadedCoco;
    mobileNetModel = loadedMobile;

    if (handCropCanvas) {
      try {
        await mobileNetModel.classify(handCropCanvas, 1);
      } catch {}
    }

    modelsLoaded = true;
    cacheStats.loadTimeMs = Math.round(performance.now() - t0);
    self.postMessage({ type: 'WORKER_READY', cacheStats });
  } catch (err) {
    self.postMessage({
      type: 'WORKER_ERROR',
      message: err?.message || 'Gagal memuat model di Web Worker.',
    });
  }
}

function computeFrameSegAndRatios(sourceType, srcW, srcH, handLandmarks, segActive, segMode, isViewMirrored) {
  if (!segCtx) {
    return {
      motionIntensity: 0,
      semanticRatios: { person: 0, hand: 0, fruit: 0, living: 0, object: 0, motion: 0 },
      segRgbaBuffer: null,
    };
  }

  segCtx.drawImage(frameCanvas, 0, 0, SEG_WIDTH, SEG_HEIGHT);
  const currPixels = segCtx.getImageData(0, 0, SEG_WIDTH, SEG_HEIGHT).data;
  const totalCells = SEG_WIDTH * SEG_HEIGHT;

  // Estimasi kecerahan & kontras cepat (stride-4) untuk memandu pra-pemrosesan deteksi gaya YOLO
  let lumaSum = 0;
  let lumaSqSum = 0;
  let lumaSamples = 0;
  for (let i = 0; i < totalCells; i += 4) {
    const p = i * 4;
    const lum = 0.299 * currPixels[p] + 0.587 * currPixels[p + 1] + 0.114 * currPixels[p + 2];
    lumaSum += lum;
    lumaSqSum += lum * lum;
    lumaSamples += 1;
  }
  const lumaMean = lumaSum / Math.max(1, lumaSamples);
  const lumaStd = Math.sqrt(Math.max(0, lumaSqSum / Math.max(1, lumaSamples) - lumaMean * lumaMean));
  const scaleLb = Math.min(640 / Math.max(1, srcW), 640 / Math.max(1, srcH));
  const yoloPreprocMeta = {
    lumaMean: Number(lumaMean.toFixed(1)),
    lumaStd: Number(lumaStd.toFixed(1)),
    letterboxScale: Number(scaleLb.toFixed(4)),
    needsEnhance: lumaMean < 92 || lumaMean > 188 || lumaStd < 38,
    gammaApplied: lumaMean < 92 ? 0.72 : (lumaMean > 188 ? 1.25 : 1.0),
  };

  if (segActive) segGrid.fill(0);

  let totalAbsDiff = 0;
  let motionIntensity = 0;

  if (sourceType !== 'image' && prevSegPixels && prevSegPixels.length === currPixels.length) {
    for (let i = 0; i < totalCells; i += 1) {
      const p = i * 4;
      const delta =
        (Math.abs(currPixels[p] - prevSegPixels[p]) +
          Math.abs(currPixels[p + 1] - prevSegPixels[p + 1]) +
          Math.abs(currPixels[p + 2] - prevSegPixels[p + 2])) /
        3;
      totalAbsDiff += delta;
      if (segActive && delta >= 14) segGrid[i] = SEMANTIC_CLASSES.motion_active.id;
    }
    motionIntensity = Math.min(100, Math.max(0, (totalAbsDiff / totalCells / 255) * 100));
  }

  if (!prevSegPixels || prevSegPixels.length !== currPixels.length) {
    prevSegPixels = new Uint8ClampedArray(currPixels);
  } else {
    prevSegPixels.set(currPixels);
  }

  if (!segActive) {
    return {
      motionIntensity,
      semanticRatios: {
        person: 0,
        hand: 0,
        fruit: 0,
        living: 0,
        object: 0,
        motion: Math.round(motionIntensity),
      },
      yoloPreprocMeta,
      segRgbaBuffer: null,
    };
  }

  const combined = [...latestDetections, ...latestSecondary];
  combined.sort((a, b) => ((b.bbox?.[2] || 0) * (b.bbox?.[3] || 0)) - ((a.bbox?.[2] || 0) * (a.bbox?.[3] || 0)));

  for (const det of combined) {
    const [bx, by, bw, bh] = det.bbox || [0, 0, 0, 0];
    if (bw <= 0 || bh <= 0) continue;

    const tax = classifyObjectTaxonomy(det.rawClass || det.class);
    const classId = (SEMANTIC_CLASSES[tax.group] || SEMANTIC_CLASSES.object_non_living).id;
    const x0 = Math.max(0, Math.floor((bx / srcW) * SEG_WIDTH));
    const y0 = Math.max(0, Math.floor((by / srcH) * SEG_HEIGHT));
    const x1 = Math.min(SEG_WIDTH - 1, Math.ceil(((bx + bw) / srcW) * SEG_WIDTH));
    const y1 = Math.min(SEG_HEIGHT - 1, Math.ceil(((by + bh) / srcH) * SEG_HEIGHT));

    let bgR = 0, bgG = 0, bgB = 0, bgCount = 0;
    for (let gy = y0; gy <= y1; gy += 1) {
      for (let gx = x0; gx <= x1; gx += 1) {
        if (gy === y0 || gy === y1 || gx === x0 || gx === x1) {
          const p = (gy * SEG_WIDTH + gx) * 4;
          bgR += currPixels[p];
          bgG += currPixels[p + 1];
          bgB += currPixels[p + 2];
          bgCount += 1;
        }
      }
    }
    const meanBgR = bgCount ? bgR / bgCount : 0;
    const meanBgG = bgCount ? bgG / bgCount : 0;
    const meanBgB = bgCount ? bgB / bgCount : 0;
    const cx = (x0 + x1) * 0.5;
    const cy = (y0 + y1) * 0.5;
    const rx = Math.max(1, (x1 - x0) * 0.5);
    const ry = Math.max(1, (y1 - y0) * 0.5);

    for (let gy = y0; gy <= y1; gy += 1) {
      for (let gx = x0; gx <= x1; gx += 1) {
        const idx = gy * SEG_WIDTH + gx;
        const p = idx * 4;
        const colorDist = Math.hypot(
          currPixels[p] - meanBgR,
          currPixels[p + 1] - meanBgG,
          currPixels[p + 2] - meanBgB
        );
        const normDistSq = ((gx - cx) / rx) ** 2 + ((gy - cy) / ry) ** 2;
        if (colorDist >= 26 || normDistSq <= 0.48) {
          segGrid[idx] = classId;
        }
      }
    }
  }

  const handId = SEMANTIC_CLASSES.hand.id;
  for (const landmarks of handLandmarks || []) {
    for (const [sIdx, eIdx] of HAND_FALLBACK_CONNECTIONS) {
      const p1 = landmarks[sIdx];
      const p2 = landmarks[eIdx];
      if (!p1 || !p2) continue;
      for (let t = 0; t <= 4; t += 1) {
        const frac = t / 4;
        const gxCenter = Math.round((p1.x + (p2.x - p1.x) * frac) * (SEG_WIDTH - 1));
        const gyCenter = Math.round((p1.y + (p2.y - p1.y) * frac) * (SEG_HEIGHT - 1));
        for (let dy = -1; dy <= 1; dy += 1) {
          for (let dx = -1; dx <= 1; dx += 1) {
            const gx = gxCenter + dx;
            const gy = gyCenter + dy;
            if (gx >= 0 && gx < SEG_WIDTH && gy >= 0 && gy < SEG_HEIGHT) {
              segGrid[gy * SEG_WIDTH + gx] = handId;
            }
          }
        }
      }
    }
  }

  const rgba = new Uint8ClampedArray(SEG_WIDTH * SEG_HEIGHT * 4);
  const counts = new Uint32Array(SEMANTIC_BY_ID.length);
  const alphaBoost = segMode === 'mask_only' ? 1.65 : 1.0;

  for (let gy = 0; gy < SEG_HEIGHT; gy += 1) {
    for (let gx = 0; gx < SEG_WIDTH; gx += 1) {
      const cid = segGrid[gy * SEG_WIDTH + gx];
      counts[cid] += 1;
      const dstGx = isViewMirrored ? (SEG_WIDTH - 1 - gx) : gx;
      const dp = (gy * SEG_WIDTH + dstGx) * 4;
      const c = SEMANTIC_BY_ID[cid].rgba;
      rgba[dp] = c[0];
      rgba[dp + 1] = c[1];
      rgba[dp + 2] = c[2];
      rgba[dp + 3] = Math.min(230, Math.round(c[3] * alphaBoost));
    }
  }

  return {
    motionIntensity,
    semanticRatios: {
      person: Math.round((counts[1] / totalCells) * 100),
      hand: Math.round((counts[2] / totalCells) * 100),
      fruit: Math.round((counts[3] / totalCells) * 100),
      living: Math.round((counts[4] / totalCells) * 100),
      object: Math.round((counts[5] / totalCells) * 100),
      motion: Math.round((counts[6] / totalCells) * 100),
    },
    yoloPreprocMeta,
    segRgbaBuffer: rgba.buffer,
  };
}

// Pemindaian multi-zona menyeluruh (ROI Tangan + Tengah + Kuadran) agar seluruh benda di covering kamera terdeteksi
async function runFullCoverageSecondaryScan(srcW, srcH, handLandmarks) {
  if (!mobileNetModel || !handCropCtx || !srcW || !srcH) return;

  const zones = [];
  if (handLandmarks && handLandmarks.length > 0) {
    handLandmarks.slice(0, 2).forEach((pts, hIdx) => {
      let minX = 1, minY = 1, maxX = 0, maxY = 0;
      for (const p of pts) {
        if (p.x < minX) minX = p.x;
        if (p.y < minY) minY = p.y;
        if (p.x > maxX) maxX = p.x;
        if (p.y > maxY) maxY = p.y;
      }
      const pad = 0.16;
      const nx = Math.max(0, minX - pad);
      const ny = Math.max(0, minY - pad);
      const nw = Math.min(1 - nx, maxX - minX + pad * 2);
      const nh = Math.min(1 - ny, maxY - minY + pad * 2);
      zones.push({
        key: `hand-${hIdx}`,
        source: 'mobilenet-hand-roi',
        x: nx * srcW,
        y: ny * srcH,
        size: Math.max(80, Math.max(nw * srcW, nh * srcH)),
      });
    });
  }

  zones.push(
    { key: 'center', source: 'mobilenet-center', x: srcW * 0.22, y: srcH * 0.18, size: Math.min(srcW, srcH) * 0.56 },
    { key: 'quad-tl', source: 'mobilenet-sweep', x: srcW * 0.04, y: srcH * 0.05, size: Math.min(srcW, srcH) * 0.48 },
    { key: 'quad-tr', source: 'mobilenet-sweep', x: srcW * 0.48, y: srcH * 0.05, size: Math.min(srcW, srcH) * 0.48 },
    { key: 'quad-bl', source: 'mobilenet-sweep', x: srcW * 0.04, y: srcH * 0.46, size: Math.min(srcW, srcH) * 0.48 },
    { key: 'quad-br', source: 'mobilenet-sweep', x: srcW * 0.48, y: srcH * 0.46, size: Math.min(srcW, srcH) * 0.48 }
  );

  // Pindai zona tangan + 1 zona sapuan per siklus agar FPS tetap ringan (>15 FPS)
  const scanQueue = [];
  for (const z of zones) {
    if (z.key.startsWith('hand-')) scanQueue.push(z);
  }
  const nonHandZones = zones.filter((z) => !z.key.startsWith('hand-'));
  const picked = nonHandZones[secondaryScanCursor % nonHandZones.length];
  secondaryScanCursor += 1;
  if (picked) scanQueue.push(picked);

  const cocoClasses = new Set(latestDetections.map((d) => String(d.class).toLowerCase()));
  const nowMs = Date.now();

  for (const zone of scanQueue.slice(0, 2)) {
    const safeSize = Math.max(64, Math.min(zone.size, Math.min(srcW, srcH)));
    const sx = Math.max(0, Math.min(srcW - safeSize, zone.x));
    const sy = Math.max(0, Math.min(srcH - safeSize, zone.y));
    handCropCtx.clearRect(0, 0, 224, 224);
    handCropCtx.drawImage(frameCanvas, sx, sy, safeSize, safeSize, 0, 0, 224, 224);

    const preds = await mobileNetModel.classify(handCropCanvas, 3);
    let foundZone = false;
    for (const pred of preds || []) {
      if ((pred.probability || 0) < 0.19) continue;
      const primaryName = String(pred.className || '').split(',')[0].trim();
      const tax = classifyObjectTaxonomy(pred.className);
      if (tax.isPerson && cocoClasses.has('person')) continue;
      if (!cocoClasses.has(primaryName.toLowerCase())) {
        secondaryZoneMap.set(zone.key, {
          bbox: [sx, sy, safeSize, safeSize],
          class: primaryName,
          rawClass: pred.className,
          score: pred.probability,
          source: zone.source,
          updatedAt: nowMs,
        });
        foundZone = true;
        break;
      }
    }
    if (!foundZone) secondaryZoneMap.delete(zone.key);
  }

  // Kedaluwarsa zona setelah 2.6 detik & gabungkan objek unik lintas zona
  const merged = [];
  const seenNames = new Set();
  for (const [k, item] of secondaryZoneMap.entries()) {
    if (nowMs - item.updatedAt > 2600) {
      secondaryZoneMap.delete(k);
      continue;
    }
    const lower = item.class.toLowerCase();
    if (cocoClasses.has(lower) || seenNames.has(lower)) continue;
    seenNames.add(lower);
    merged.push(item);
    if (merged.length >= 6) break;
  }
  latestSecondary = merged;
}

self.onmessage = async (event) => {
  const msg = event.data || {};

  if (msg.type === 'RESET_STATE') {
    prevSegPixels = null;
    latestDetections = [];
    latestSecondary = [];
    secondaryZoneMap.clear();
    deepPatternTracks.clear();
    nextTrackId = 1;
    latestDeepPatternStats = {
      trackedCount: 0,
      recoveredCount: 0,
      dlEmbeddingsActive: false,
      softNmsSuppressed: 0,
      avgTrackStability: 0,
      cooccurrencePatterns: [],
    };
    secondaryScanCursor = 0;
    segGrid.fill(0);
    return;
  }

  if (msg.type === 'PROCESS_FRAME') {
    const bitmap = msg.imageBitmap;
    const t0 = performance.now();

    try {
      if (!bitmap || !frameCtx || !modelsLoaded) {
        self.postMessage({
          type: 'FRAME_ERROR',
          generation: msg.generation,
          reason: !modelsLoaded ? 'Model Web Worker belum siap.' : 'Bitmap atau konteks tidak tersedia.',
        });
        return;
      }

      const w = bitmap.width || 320;
      const h = bitmap.height || 240;
      if (frameCanvas.width !== w || frameCanvas.height !== h) {
        frameCanvas.width = w;
        frameCanvas.height = h;
      }
      frameCtx.drawImage(bitmap, 0, 0, w, h);

      const segActive = msg.segMode !== 'off';
      const segOut = computeFrameSegAndRatios(
        msg.sourceType || 'camera',
        w,
        h,
        msg.handLandmarks || [],
        segActive,
        msg.segMode || 'overlay',
        Boolean(msg.isViewMirrored)
      );

      let detectSourceCanvas = frameCanvas;
      if (segOut.yoloPreprocMeta?.needsEnhance && preprocCtx) {
        if (preprocCanvas.width !== w || preprocCanvas.height !== h) {
          preprocCanvas.width = w;
          preprocCanvas.height = h;
        }
        const brightPct = segOut.yoloPreprocMeta.lumaMean < 92 ? 124 : (segOut.yoloPreprocMeta.lumaMean > 188 ? 88 : 102);
        const contrastPct = segOut.yoloPreprocMeta.lumaStd < 38 ? 126 : 112;
        if ('filter' in preprocCtx) {
          preprocCtx.filter = `brightness(${brightPct}%) contrast(${contrastPct}%)`;
        }
        preprocCtx.drawImage(frameCanvas, 0, 0, w, h);
        if ('filter' in preprocCtx) preprocCtx.filter = 'none';
        detectSourceCanvas = preprocCanvas;
      }

      if (msg.runObjectDetect && objectModel && !isDetectingObj) {
        isDetectingObj = true;
        try {
          const preds = await objectModel.detect(detectSourceCanvas, 25, 0.23);
          latestDetections = refineDetectionsWithDeepPatternTracker(
            preds,
            detectSourceCanvas,
            w,
            h,
            msg.handLandmarks || [],
            Boolean(msg.runSecondaryCrop)
          );
        } catch (detectErr) {
          // Pemulihan otomatis WebGL loss -> CPU backend agar kamera tetap berjalan
          if (self.tf && self.tf.getBackend && self.tf.getBackend() !== 'cpu') {
            try { await self.tf.setBackend('cpu'); await self.tf.ready(); cacheStats.backend = 'cpu'; } catch {}
          }
        } finally {
          isDetectingObj = false;
        }
      }

      if (msg.runSecondaryCrop && mobileNetModel && !isDetectingCrop) {
        isDetectingCrop = true;
        try {
          await runFullCoverageSecondaryScan(w, h, msg.handLandmarks || []);
        } catch {} finally {
          isDetectingCrop = false;
        }
      }

      const yoloSegAnnotations = latestDetections.slice(0, 12).map((det) => {
        const [bx, by, bw, bh] = det.bbox || [0, 0, 0, 0];
        const x1 = Number(Math.max(0, Math.min(1, bx / Math.max(1, w))).toFixed(4));
        const y1 = Number(Math.max(0, Math.min(1, by / Math.max(1, h))).toFixed(4));
        const x2 = Number(Math.max(0, Math.min(1, (bx + bw) / Math.max(1, w))).toFixed(4));
        const y2 = Number(Math.max(0, Math.min(1, (by + bh) / Math.max(1, h))).toFixed(4));
        const tax = classifyObjectTaxonomy(det.rawClass || det.class);
        return {
          classGroup: tax.group,
          className: det.class,
          score: Number((det.score || 0).toFixed(3)),
          polygonNorm: [x1, y1, x2, y1, x2, y2, x1, y2],
        };
      });

      const transferables = segOut.segRgbaBuffer ? [segOut.segRgbaBuffer] : [];
      self.postMessage(
        {
          type: 'FRAME_RESULT',
          generation: msg.generation,
          sourceType: msg.sourceType,
          motionIntensity: segOut.motionIntensity,
          semanticRatios: segOut.semanticRatios,
          yoloPreprocMeta: segOut.yoloPreprocMeta,
          yoloSegAnnotations,
          deepPatternStats: latestDeepPatternStats,
          segRgbaBuffer: segOut.segRgbaBuffer,
          detections: latestDetections,
          secondaryDetections: latestSecondary,
          workerInferenceMs: Number((performance.now() - t0).toFixed(2)),
          cacheStats,
        },
        transferables
      );
    } catch (frameErr) {
      self.postMessage({
        type: 'FRAME_ERROR',
        generation: msg.generation,
        reason: frameErr?.message || 'Gagal memproses frame di Web Worker',
      });
    } finally {
      if (bitmap && typeof bitmap.close === 'function') {
        bitmap.close();
      }
    }
  }
};

initWorkerModels();
