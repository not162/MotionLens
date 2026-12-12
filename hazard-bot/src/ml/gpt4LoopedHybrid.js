// Arsitektur Hybrid Belakang Layar: Looped Transformer Mini + Generative Pre-trained Transformer 4 (GPT-4 Mini)
// Menyandikan peristiwa pengamatan real-time (wajah, mata, hidung, mimik, jari, gerakan tangan, pola gerak, & objek)
// menjadi urutan token multimodal (32 token) lalu memprediksi pola perilaku berikutnya serta mengkalibrasi bobot.

export const PATTERN_VOCAB = [
  'SCENE_STATIC', 'SCENE_LOW_MOTION', 'SCENE_ACTIVE_MOTION', 'SCENE_RAPID_IMPULSE',
  'FACE_ABSENT', 'FACE_NEUTRAL', 'FACE_SMILE_HAPPY', 'FACE_SURPRISE_OPEN',
  'FACE_FOCUSED_BROW', 'FACE_BLINK_TIRED', 'HAND_ABSENT', 'HAND_FIST_GRIP',
  'HAND_POINT_1', 'HAND_PEACE_2', 'HAND_OPEN_5', 'HAND_PINCH_HOLD',
  'GESTURE_IDLE', 'GESTURE_WAVE_OSC', 'GESTURE_MANIPULATE_OBJ', 'GESTURE_FAST_SWEEP',
  'CTX_PERSON_ONLY', 'CTX_WITH_FRUIT', 'CTX_WITH_TOOL_NONLIVING', 'CTX_MULTI_OBJECT_RICH',
  'EYES_OPEN_TRACKED', 'EYES_BLINK_MICRO', 'NOSE_CENTERED', 'NOSE_OFF_AXIS',
  'PATTERN_STABLE', 'PATTERN_TRANSITION', 'PATTERN_EXPRESSIVE', 'PATTERN_ALERT',
];

function clamp(v, lo, hi) {
  return Math.max(lo, Math.min(hi, v));
}

function roundDp(v, dp = 4) {
  const f = 10 ** dp;
  return Math.round(v * f) / f;
}

function silu(x) {
  return x / (1 + Math.exp(-clamp(x, -20, 20)));
}

function rmsNorm(vec) {
  const n = vec.length || 1;
  let sumSq = 0;
  for (let i = 0; i < n; i += 1) sumSq += vec[i] * vec[i];
  const rms = Math.sqrt(sumSq / n + 1e-6);
  return vec.map((v) => v / rms);
}

// Memetakan telemetri multimodal real-time kamera menjadi sekuens token diskret GPT-4 (0..31)
export function encodeMultimodalTelemetryToTokens({
  motionIntensity = 0,
  faceMetrics = null,
  handMetrics = null,
  objectCounts = {},
  gesturePattern = 'Statis',
} = {}) {
  const tokens = [];

  // 1. Token gerakan latar/frame (0..3)
  if (motionIntensity < 2) tokens.push(0);
  else if (motionIntensity < 10) tokens.push(1);
  else if (motionIntensity < 28) tokens.push(2);
  else tokens.push(3);

  // 2. Token wajah & mimik (4..9) + mata (24..25) + hidung (26..27)
  if (!faceMetrics || !faceMetrics.detected) {
    tokens.push(4);
  } else {
    const expr = String(faceMetrics.expression || 'Netral').toLowerCase();
    if (expr.includes('senyum') || expr.includes('senang')) tokens.push(6);
    else if (expr.includes('terkejut') || expr.includes('terbuka')) tokens.push(7);
    else if (expr.includes('cemberut') || expr.includes('fokus')) tokens.push(8);
    else if (expr.includes('kedip') || expr.includes('antuk')) tokens.push(9);
    else tokens.push(5);

    tokens.push(faceMetrics.isBlinking ? 25 : 24);
    tokens.push(faceMetrics.noseCentered !== false ? 26 : 27);
  }

  // 3. Token tangan & jari (10..15)
  if (!handMetrics || Number(handMetrics.handCount || 0) === 0) {
    tokens.push(10);
  } else {
    const posture = String(handMetrics.posture || '').toLowerCase();
    if (posture.includes('genggam') || posture.includes('kepal')) tokens.push(11);
    else if (posture.includes('tunjuk') || posture.includes('1 jari')) tokens.push(12);
    else if (posture.includes('peace') || posture.includes('2 jari')) tokens.push(13);
    else if (posture.includes('terbuka') || posture.includes('5 jari')) tokens.push(14);
    else tokens.push(15);
  }

  // 4. Token pola gerakan tangan (16..19)
  const pat = String(gesturePattern || '').toLowerCase();
  if (pat.includes('lambai') || pat.includes('osilasi')) tokens.push(17);
  else if (pat.includes('manipulasi') || pat.includes('pegang')) tokens.push(18);
  else if (pat.includes('cepat') || pat.includes('impuls')) tokens.push(19);
  else tokens.push(16);

  // 5. Token konteks seluruh objek terlihat di frame (20..23)
  const uniqueObj = Number(objectCounts.uniqueCount ?? Object.keys(objectCounts || {}).length ?? 0);
  if (Number(objectCounts.fruit || 0) > 0) tokens.push(21);
  else if (uniqueObj >= 3) tokens.push(23);
  else if (Number(objectCounts.nonLiving || 0) > 0) tokens.push(22);
  else tokens.push(20);

  // 6. Token status pola global (28..31)
  if (pat.includes('anomali') || pat.includes('cepat')) tokens.push(31);
  else if (tokens.includes(6) || tokens.includes(7)) tokens.push(30);
  else if (motionIntensity > 8) tokens.push(29);
  else tokens.push(28);

  return tokens;
}

// Menjalankan arsitektur gabungan Looped Transformer + GPT-4 Causal Decoder (identik dengan spesifikasi Go & Python)
export function runGpt4LoopedHybridEngine({
  features = [62, 82, 55, 76],
  patternTokens = [2, 6, 14, 18, 24, 30],
  maxLoops = 3,
  pythonFlow = null,
} = {}) {
  const t0 = performance.now();
  const safeFeatures = Array.isArray(features) && features.length >= 4
    ? features.slice(0, 4).map((v) => clamp(Number(v) || 0, 0, 100))
    : [62, 82, 55, 76];
  const loopsCap = Math.max(1, Math.min(6, Number(maxLoops) || 3));
  const dModel = 16;
  const nHeads = 4;
  const headDim = dModel / nHeads;

  // Tahap 1: Looped Transformer weight-tied recurrent refinement
  let h = Array.from({ length: dModel }, (_, i) =>
    Math.tanh((safeFeatures[i % 4] / 100) * 0.85 + 0.15 * Math.sin((i + 1) * 0.7))
  );
  let prevNorm = 0;
  let loopsExecuted = 0;
  let loopedEarlyExited = false;

  for (let loop = 0; loop < loopsCap; loop += 1) {
    loopsExecuted += 1;
    const normed = rmsNorm(h);
    const nextH = new Array(dModel);
    let normSq = 0;
    for (let i = 0; i < dModel; i += 1) {
      let attnMix = 0;
      for (let j = 0; j < dModel; j += 1) {
        attnMix += (normed[j] * Math.cos((i - j) * 0.45)) / dModel;
      }
      const gate = silu(normed[i] * 1.15 + attnMix * 0.35);
      const val = 0.65 * h[i] + 0.35 * Math.tanh(gate);
      nextH[i] = val;
      normSq += val * val;
    }
    const currNorm = Math.sqrt(normSq);
    const delta = Math.abs(currNorm - prevNorm);
    h = nextH;
    prevNorm = currNorm;
    if (loop >= 1 && delta < 0.0025) {
      loopedEarlyExited = true;
      break;
    }
  }

  let hNormSq = 0;
  for (const v of h) hNormSq += v * v;

  // Tahap 2: GPT-4 Causal Self-Attention (RoPE + RMSNorm + SwiGLU FFN)
  let seqTokens = Array.isArray(patternTokens) && patternTokens.length > 0
    ? patternTokens.slice(-24).map((t) => ((Math.trunc(Number(t) || 0) % 32) + 32) % 32)
    : [0, 5, 10, 16, 28];

  const seq = seqTokens.map((tok, pos) => {
    const raw = new Array(dModel);
    for (let d = 0; d < dModel; d += 1) {
      const theta = pos / Math.pow(10000, (2 * Math.floor(d / 2)) / dModel);
      const baseEmb = Math.sin((tok + 1) * 0.41 + d * 0.33);
      const ropeShift = 0.25 * Math.cos(theta + d * 0.1);
      raw[d] = baseEmb + ropeShift + 0.2 * h[d];
    }
    return rmsNorm(raw);
  });

  const lastPos = seq.length - 1;
  const q = seq[lastPos];
  const attnOut = new Array(dModel).fill(0);

  for (let head = 0; head < nHeads; head += 1) {
    const s0 = head * headDim;
    const scores = new Array(seq.length);
    let maxScore = -Infinity;
    for (let s = 0; s <= lastPos; s += 1) {
      let dot = 0;
      for (let d = 0; d < headDim; d += 1) {
        dot += q[s0 + d] * seq[s][s0 + d];
      }
      scores[s] = dot / Math.sqrt(headDim);
      if (scores[s] > maxScore) maxScore = scores[s];
    }
    let expSum = 0;
    const wArr = new Array(seq.length);
    for (let s = 0; s <= lastPos; s += 1) {
      wArr[s] = Math.exp(clamp(scores[s] - maxScore, -20, 20));
      expSum += wArr[s];
    }
    for (let s = 0; s <= lastPos; s += 1) {
      const w = wArr[s] / Math.max(1e-9, expSum);
      for (let d = 0; d < headDim; d += 1) {
        attnOut[s0 + d] += w * seq[s][s0 + d];
      }
    }
  }

  const residual = q.map((v, d) => v + 0.5 * attnOut[d]);
  const normRes = rmsNorm(residual);
  const ffnOut = residual.map(
    (v, d) => v + 0.4 * silu(normRes[d] * 1.3) * Math.tanh(normRes[(d + 3) % dModel])
  );

  const lastTok = seqTokens[lastPos];
  const logits = new Array(32);
  let maxLogit = -Infinity;
  for (let v = 0; v < 32; v += 1) {
    let sc = 0;
    for (let d = 0; d < dModel; d += 1) {
      const basis = Math.sin((v + 1) * 0.41 + d * 0.33) + 0.15 * Math.cos((v * d + 1) * 0.19);
      sc += ffnOut[d] * basis;
    }
    if (v === lastTok) sc += 0.35;
    else if (Math.floor(v / 4) !== Math.floor(lastTok / 4)) sc += 0.22;
    logits[v] = sc;
    if (sc > maxLogit) maxLogit = sc;
  }

  let expSum = 0;
  const probs = logits.map((z) => {
    const e = Math.exp(clamp(z - maxLogit, -20, 20));
    expSum += e;
    return e;
  });
  for (let v = 0; v < 32; v += 1) probs[v] /= Math.max(1e-9, expSum);

  let entropy = 0;
  let bestId = 0;
  for (let v = 0; v < 32; v += 1) {
    const p = Math.max(1e-9, probs[v]);
    entropy -= p * Math.log(p);
    if (probs[v] > probs[bestId]) bestId = v;
  }
  const causalPerplexity = Math.exp(entropy);

  const ranked = probs
    .map((p, idx) => ({ tokenId: idx, tokenLabel: PATTERN_VOCAB[idx], probability: roundDp(p, 4) }))
    .sort((a, b) => b.probability - a.probability)
    .slice(0, 3);

  const pyBonus = pythonFlow?.activity !== undefined ? (Number(pythonFlow.activity) - safeFeatures[0]) * 0.1 : 0;
  const combinedQualityScore = clamp(
    0.35 * safeFeatures[0] + 0.25 * safeFeatures[1] + 0.2 * safeFeatures[2] + 0.2 * safeFeatures[3] + pyBonus,
    0,
    100
  );

  const adj = Math.tanh(h[0]) * 0.025;
  const w0 = clamp(0.35 + adj, 0.15, 0.5);
  const w1 = clamp(0.25 - adj * 0.5, 0.15, 0.45);
  const w2 = clamp(0.2 + Math.tanh(h[1]) * 0.015, 0.1, 0.35);
  const w3 = clamp(1 - (w0 + w1 + w2), 0.1, 0.35);
  const wSum = w0 + w1 + w2 + w3;

  return {
    architecture: 'LoopedTransformer + GenerativePretrainedTransformer4Mini',
    loopedLatentNorm: roundDp(Math.sqrt(hNormSq), 4),
    loopsExecuted,
    loopedEarlyExited,
    gpt4NextTokenId: bestId,
    gpt4NextTokenLabel: PATTERN_VOCAB[bestId],
    gpt4TopPredictions: ranked,
    causalPerplexity: roundDp(causalPerplexity, 4),
    combinedQualityScore: roundDp(combinedQualityScore, 2),
    refinedWeights: [w0 / wSum, w1 / wSum, w2 / wSum, w3 / wSum].map((w) => roundDp(w, 4)),
    latencyMs: roundDp(performance.now() - t0, 3),
  };
}
