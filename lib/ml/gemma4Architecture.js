// Implementasi Arsitektur Gemma 4 (Visual Guide by Maarten Grootendorst) — Khusus Belakang Layar:
// 1. Interleaving Layers (Local Sliding Window + Global Full Attention, lapisan terakhir SELALU Global)
// 2. K=V (Keys disamakan dengan Values khusus pada Global Attention layers)
// 3. p-RoPE (Proportional / Low-Frequency-Pruned RoPE pada Global Attention layers, 25% rotated + 75% semantic preservation)
// 4. Per-Layer Embeddings (PLE) dengan residual gating ringan
// 5. Encoder-Free Unified Multimodal Patch/Audio Projection (12B/Edge style) & Sparse MoE Router (26B A4B style)
// 6. Attention & Final Logit Soft-Capping (tanh * softcap)

function clamp(v, lo, hi) {
  return Math.max(lo, Math.min(hi, Number(v) || 0));
}

function l2Norm(vec) {
  let s = 0;
  for (let i = 0; i < vec.length; i += 1) s += vec[i] * vec[i];
  return Math.sqrt(s);
}

function cosineSim(a, b) {
  const na = l2Norm(a);
  const nb = l2Norm(b);
  if (na <= 1e-12 || nb <= 1e-12) return 0;
  let dot = 0;
  for (let i = 0; i < Math.min(a.length, b.length); i += 1) {
    dot += a[i] * b[i];
  }
  return dot / (na * nb);
}

// Soft-capping numerik gaya Gemma 4: cap * tanh(x / cap)
export function applyGemma4LogitSoftCap(logits = [], softCap = 30.0) {
  const cap = Math.max(1e-3, Number(softCap) || 30.0);
  return (Array.isArray(logits) ? logits : []).map((x) => {
    const val = cap * Math.tanh((Number(x) || 0) / cap);
    return Number(val.toFixed(6));
  });
}

// 1. Interleaving Layers: Local Sliding Window + Periodic Global Attention (Lapisan Terakhir SELALU Global)
export function buildInterleavingSchedule(numLayers = 10, localPerGlobal = 4, slidingWindowSize = 512) {
  const total = Math.max(2, Math.min(64, Math.floor(Number(numLayers) || 10)));
  const cadence = Math.max(1, Math.floor(Number(localPerGlobal) || 4)) + 1;
  const schedule = [];
  for (let i = 0; i < total; i += 1) {
    const isLast = i === total - 1;
    const isPeriodicGlobal = (i + 1) % cadence === 0;
    const isGlobal = isLast || isPeriodicGlobal;
    schedule.push({
      layerIndex: i,
      kind: isGlobal ? 'GLOBAL' : 'LOCAL_SLIDING_WINDOW',
      windowSize: isGlobal ? null : slidingWindowSize,
      kEqualsV: isGlobal,
      ropeMode: isGlobal ? 'p-RoPE' : 'standard-RoPE',
      rotaryFraction: isGlobal ? 0.25 : 1.0,
      isFinalLayer: isLast,
    });
  }
  return schedule;
}

// 2. p-RoPE (Proportional / Low-Frequency-Pruned RoPE):
// Pada Global layers hanya sebagian kecil dimensi awal (frekuensi tinggi, mis. 25%) yang diputar RoPE,
// sedangkan dimensi frekuensi rendah sisanya (75%) dipangkas rotasinya untuk menjaga kemurnian semantik.
export function applyProportionalRoPE(vec, position = 0, { isGlobal = true, rotaryFraction = 0.25, baseTheta = 10000 } = {}) {
  const src = Array.isArray(vec) ? vec.map((v) => Number(v) || 0) : [];
  const d = src.length;
  if (d < 2) return { rotated: src, totalDims: d, rotatedDims: 0, prunedLowFreqDims: d, normPreservedDiff: 0 };

  const p = isGlobal ? clamp(rotaryFraction, 0.05, 1.0) : 1.0;
  const rotPairs = Math.max(1, Math.floor((d * p) / 2));
  const rotatedDims = Math.min(d - (d % 2), rotPairs * 2);
  const prunedLowFreqDims = d - rotatedDims;

  const out = [...src];
  const pos = Number(position) || 0;
  for (let i = 0; i < rotatedDims; i += 2) {
    const freqExp = -i / Math.max(2, rotatedDims);
    const theta = pos * Math.pow(baseTheta, freqExp);
    const c = Math.cos(theta);
    const s = Math.sin(theta);
    const x0 = out[i];
    const x1 = out[i + 1];
    out[i] = Number((x0 * c - x1 * s).toFixed(6));
    out[i + 1] = Number((x0 * s + x1 * c).toFixed(6));
  }

  // Dimensi ke-rotatedDims .. d-1 tidak diputar (low-frequency pruned) agar semantik utuh
  const normBefore = l2Norm(src);
  const normAfter = l2Norm(out);
  return {
    rotated: out,
    mode: isGlobal ? 'p-RoPE' : 'standard-RoPE',
    totalDims: d,
    rotatedDims,
    prunedLowFreqDims,
    rotaryFractionApplied: Number((rotatedDims / d).toFixed(4)),
    normPreservedDiff: Number(Math.abs(normAfter - normBefore).toFixed(7)),
  };
}

// 3. K=V khusus Global Attention layers (v_proj = None, V diset ekuivalen dengan K -> hemat 50% memori KV global)
export function applyGemma4GlobalKVSharing(kVec, vVec, { isGlobal = true } = {}) {
  const k = (Array.isArray(kVec) ? kVec : []).map((x) => Number(x) || 0);
  const vOrig = (Array.isArray(vVec) ? vVec : k).map((x) => Number(x) || 0);
  if (!isGlobal) {
    return {
      isGlobal: false,
      kEqualsV: false,
      k,
      v: vOrig,
      kvMemorySavingsPct: 0,
      kvCosineSimilarity: Number(cosineSim(k, vOrig).toFixed(6)),
      maxAbsDiffKV: null,
    };
  }
  const vShared = [...k]; // K = V untuk global attention
  let maxDiff = 0;
  for (let i = 0; i < k.length; i += 1) {
    maxDiff = Math.max(maxDiff, Math.abs(k[i] - vShared[i]));
  }
  return {
    isGlobal: true,
    kEqualsV: true,
    vProjDisabled: true,
    k,
    v: vShared,
    kvMemorySavingsPct: 50,
    kvCosineSimilarity: Number(cosineSim(k, vShared).toFixed(6)),
    maxAbsDiffKV: Number(maxDiff.toFixed(8)),
  };
}

// 4. Per-Layer Embeddings (PLE): setiap layer menerima sinyal embedding spesifik ter-gate
export function applyPerLayerEmbedding(hiddenState, layerIndex, tokenSeed = 7) {
  const dim = hiddenState.length;
  const out = new Array(dim);
  const gate = 1 / (1 + Math.exp(-(0.45 - layerIndex * 0.04)));
  for (let i = 0; i < dim; i += 1) {
    const pleVal = 0.14 * Math.sin((layerIndex + 1) * 0.73 + (i + 1) * 0.41 + tokenSeed * 0.19);
    out[i] = Number((hiddenState[i] + gate * pleVal).toFixed(6));
  }
  return { updatedHidden: out, pleGateWeight: Number(gate.toFixed(4)) };
}

// 5. Encoder-Free Multimodal Embedding Projection (Vision + Motion + Acoustic langsung ke ruang d_model=16)
export function projectEncoderFreeMultimodal({
  visionRatios = {},
  motionIntensity = 0,
  acousticSummary = {},
  dim = 16,
} = {}) {
  const baseFeatures = [
    clamp((visionRatios.person ?? 0) / 100, 0, 1),
    clamp((visionRatios.hand ?? 0) / 100, 0, 1),
    clamp((visionRatios.fruit ?? 0) / 100, 0, 1),
    clamp((visionRatios.living ?? 0) / 100, 0, 1),
    clamp((visionRatios.object ?? 0) / 100, 0, 1),
    clamp((visionRatios.motion ?? motionIntensity ?? 0) / 100, 0, 1),
    clamp((acousticSummary.clarityScore ?? 82) / 100, 0, 1),
    clamp((acousticSummary.snrAfterDb ?? acousticSummary.snrDb ?? 22) / 40, 0, 1),
  ];
  const d = Math.max(8, dim);
  const embedded = new Array(d);
  for (let i = 0; i < d; i += 1) {
    const f1 = baseFeatures[i % baseFeatures.length];
    const f2 = baseFeatures[(i * 3 + 1) % baseFeatures.length];
    embedded[i] = Number((0.72 * f1 + 0.28 * f2 + 0.08 * Math.cos(i * 0.5)).toFixed(6));
  }
  return {
    strategy: 'Gemma4-EncoderFree-Unified-PatchAudio-Proj',
    embeddingDim: d,
    vector: embedded,
  };
}

// 6. Sparse Mixture-of-Experts Router (gaya Gemma 4 26B A4B: top-8 dari 128 ahli + 1 shared expert)
export function routeSparseMoeExperts(hiddenVec, { numExperts = 128, topK = 8 } = {}) {
  const logits = [];
  for (let e = 0; e < numExperts; e += 1) {
    const h = hiddenVec[e % hiddenVec.length];
    const s = h * Math.cos((e + 1) * 0.37) + 0.15 * Math.sin((e + 1) * 0.13);
    logits.push(s);
  }
  const mx = Math.max(...logits);
  const exps = logits.map((v) => Math.exp(v - mx));
  const sum = exps.reduce((a, b) => a + b, 0) || 1;
  const probs = exps.map((v, idx) => ({ expertId: idx, weight: v / sum })).sort((a, b) => b.weight - a.weight);
  const selected = probs.slice(0, topK);
  const activeWeightSum = selected.reduce((a, b) => a + b.weight, 0);
  return {
    totalExperts: numExperts,
    activeRoutedExperts: topK,
    sharedExperts: 1,
    activeParamRatioPct: Number((((topK + 1) / numExperts) * 100).toFixed(2)),
    topExpertIds: selected.map((x) => x.expertId),
    selectedMass: Number(activeWeightSum.toFixed(4)),
  };
}

// Pipeline Penuh Arsitektur Gemma 4 Belakang Layar
export function runGemma4BehindTheScenesPass({
  transcript = '',
  visionRatios = {},
  motionIntensity = 0,
  acoustic = {},
  features = [68, 82, 60, 78],
  weights = [0.35, 0.25, 0.2, 0.2],
  numLayers = 10,
  localPerGlobal = 4,
  seed = 42,
} = {}) {
  const mmProj = projectEncoderFreeMultimodal({
    visionRatios,
    motionIntensity,
    acousticSummary: acoustic,
    dim: 16,
  });
  let h = [...mmProj.vector];
  const schedule = buildInterleavingSchedule(numLayers, localPerGlobal, 512);
  const tokenPos = Math.max(1, String(transcript || '').split(/\s+/).filter(Boolean).length + (seed % 17));

  let globalLayerCount = 0;
  let localLayerCount = 0;
  let lastGlobalReport = null;
  let totalKvBytesUncompressed = 0;
  let totalKvBytesGemma4 = 0;
  const dim = h.length;

  for (const layer of schedule) {
    // PLE residual gating di tiap layer
    const ple = applyPerLayerEmbedding(h, layer.layerIndex, seed + layer.layerIndex);
    h = ple.updatedHidden;

    // Proyeksi K dan V konseptual per layer
    const kVec = h.map((v, idx) => Number((v * 0.92 + 0.05 * Math.sin(idx + layer.layerIndex)).toFixed(6)));
    const vCandidate = h.map((v, idx) => Number((v * 0.78 + 0.11 * Math.cos(idx + layer.layerIndex)).toFixed(6)));

    // p-RoPE hanya pada Global layers (standard RoPE pada Local SWA)
    const ropeRes = applyProportionalRoPE(kVec, tokenPos + layer.layerIndex, {
      isGlobal: layer.kind === 'GLOBAL',
      rotaryFraction: layer.rotaryFraction,
    });

    // K=V eksklusif pada Global layers
    const kvRes = applyGemma4GlobalKVSharing(ropeRes.rotated, vCandidate, {
      isGlobal: layer.kind === 'GLOBAL',
    });

    totalKvBytesUncompressed += dim * 2 * 4;
    totalKvBytesGemma4 += kvRes.kEqualsV ? dim * 4 : dim * 2 * 4;

    if (layer.kind === 'GLOBAL') {
      globalLayerCount += 1;
      lastGlobalReport = {
        layerIndex: layer.layerIndex,
        isFinalLayer: layer.isFinalLayer,
        kEqualsV: kvRes.kEqualsV,
        kvCosineSimilarity: kvRes.kvCosineSimilarity,
        maxAbsDiffKV: kvRes.maxAbsDiffKV,
        ropeMode: ropeRes.mode,
        rotaryFraction: ropeRes.rotaryFractionApplied,
        rotatedDims: ropeRes.rotatedDims,
        prunedLowFreqDims: ropeRes.prunedLowFreqDims,
        normPreservedDiff: ropeRes.normPreservedDiff,
      };
    } else {
      localLayerCount += 1;
    }
  }

  // Sparse MoE + Soft-Capping logits akhir (cap=30.0)
  const moeReport = routeSparseMoeExperts(h, { numExperts: 128, topK: 8 });
  const rawHeadLogits = [
    (Number(features[0]) || 50) * 0.45,
    (Number(features[1]) || 75) * 0.52,
    (Number(features[2]) || 40) * 0.61,
    (Number(features[3]) || 50) * 0.48,
  ];
  const softCappedLogits = applyGemma4LogitSoftCap(rawHeadLogits, 30.0);
  const wSum = weights.reduce((a, b) => a + (Number(b) || 0), 0) || 1;
  const weightedScore = features.reduce((a, f, i) => a + (Number(f) || 0) * ((Number(weights[i]) || 0) / wSum), 0);

  return {
    architecture: 'Gemma4-BehindTheScenes-Unified',
    referenceGuide: 'A Visual Guide to Gemma 4 (Interleaving + Global Last Layer + K=V + p-RoPE + PLE + MoE + SoftCap)',
    interleavingLayers: {
      totalLayers: schedule.length,
      localSlidingWindowLayers: localLayerCount,
      globalFullAttentionLayers: globalLayerCount,
      localToGlobalRatio: `${localPerGlobal}:1`,
      slidingWindowSize: 512,
      finalLayerKind: schedule[schedule.length - 1].kind,
      finalLayerIsAlwaysGlobal: schedule[schedule.length - 1].kind === 'GLOBAL',
      layerSequence: schedule.map((l) => (l.kind === 'GLOBAL' ? 'G' : 'L')),
    },
    globalKVSharing: {
      enabledOnlyOnGlobalLayers: true,
      vProjDisabledOnGlobal: true,
      globalLayerKEqualsV: lastGlobalReport?.kEqualsV === true,
      kvCosineSimilarity: lastGlobalReport?.kvCosineSimilarity ?? 1.0,
      maxAbsDiffKV: lastGlobalReport?.maxAbsDiffKV ?? 0.0,
      globalLayerMemoryReductionPct: 50,
      overallStackKvMemorySavingsPct: Number((((totalKvBytesUncompressed - totalKvBytesGemma4) / totalKvBytesUncompressed) * 100).toFixed(2)),
    },
    proportionalRoPE: {
      appliedOnGlobalLayers: true,
      localLayersUseStandardRoPE: true,
      globalRotaryFraction: 0.25,
      rotatedHighFreqDims: lastGlobalReport?.rotatedDims ?? 4,
      prunedLowFreqDims: lastGlobalReport?.prunedLowFreqDims ?? 12,
      normPreservedDiff: lastGlobalReport?.normPreservedDiff ?? 0,
    },
    perLayerEmbeddings: {
      enabled: true,
      layersInjected: schedule.length,
      storageOffloadHint: 'flash-lookup-ready',
    },
    encoderFreeMultimodal: mmProj,
    sparseMoE: moeReport,
    logitSoftCapping: {
      softCapValue: 30.0,
      rawLogits: rawHeadLogits.map((v) => Number(v.toFixed(4))),
      cappedLogits: softCappedLogits,
      allBoundedBelowCap: softCappedLogits.every((v) => Math.abs(v) <= 30.0),
    },
    calibratedReadoutScore: Number(weightedScore.toFixed(2)),
  };
}
