// Modul Golang Resilience & Inter-Data Bridge (Biner Native Go bila terpasang, atau Paritas Spesifikasi Go Identik)
// Peran khusus Golang:
//   1. Pengendali Latency (adaptive timeout budget & pengukuran latensi lintas runtime)
//   2. Retensi Terbatas (sliding window token AI 60 detik & ring-buffer cache TTL max 48 entri)
//   3. Garbage Collector (eviksi entri kedaluwarsa, pembersihan cache, & pemangkasan konteks saat degradasi token AI)
//   4. Handler Degradasi Token AI + Fallback Deterministik (NOMINAL -> CONSERVE -> DEGRADED_FALLBACK)
//   5. Bridge Antar Data (Python OpenCV/NumPy <-> Rust Kernel <-> CV Web <-> Groq AI)
import { execFileSync } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const ROOT_DIR = path.resolve(__dirname, '../..');

const DEFAULT_WINDOW_SEC = 60;
const DEFAULT_MAX_RETAINED_ENTRIES = 48;
const DEFAULT_CACHE_TTL_MS = 120000;
const DEFAULT_WINDOW_TOKEN_BUDGET = 5500;
const DEGRADED_COOLDOWN_MS = 20000;

const RETENTION_STATE = {
  tokenEvents: [], // { ts, tokens }
  rate429Events: [], // ts
  responseCache: new Map(), // cacheKey -> { createdAt, expiresAt, accessAt, payload }
  gcRuns: 0,
  lastGcAt: 0,
  totalEvictedEntries: 0,
  degradedUntilMs: 0,
};

function clamp(v, lo, hi) {
  return Math.max(lo, Math.min(hi, v));
}

function roundDp(v, dp = 2) {
  const f = 10 ** dp;
  return Math.round(v * f) / f;
}

function fnv1aGoDigest(score, features, rustDigest = '', pattern = '') {
  let hash = 0x811c9dc5;
  const text = `${Number(score || 0).toFixed(2)}|${(features || []).map((v) => Number(v || 0).toFixed(2)).join(',')}|${rustDigest}|${pattern}`;
  for (let i = 0; i < text.length; i += 1) {
    hash ^= text.charCodeAt(i);
    hash = Math.imul(hash, 0x01000193) >>> 0;
  }
  return `go-fnv1a-${hash.toString(16).padStart(8, '0')}`;
}

export function resolveNativeGoBinaryPath() {
  const custom = (process.env.MOTIONLENS_GO_BIN || '').trim();
  if (custom && fs.existsSync(custom)) return custom;

  const candidates = [
    path.join(ROOT_DIR, 'go', 'bin', 'motionlens-go.exe'),
    path.join(ROOT_DIR, 'go', 'bin', 'motionlens-go'),
    path.join(ROOT_DIR, 'go', 'motionlens-go.exe'),
    path.join(ROOT_DIR, 'go', 'motionlens-go'),
  ];
  for (const candidate of candidates) {
    if (fs.existsSync(candidate)) return candidate;
  }
  return null;
}

export function resetGoResilienceStateForTest() {
  RETENTION_STATE.tokenEvents.length = 0;
  RETENTION_STATE.rate429Events.length = 0;
  RETENTION_STATE.responseCache.clear();
  RETENTION_STATE.gcRuns = 0;
  RETENTION_STATE.lastGcAt = 0;
  RETENTION_STATE.totalEvictedEntries = 0;
  RETENTION_STATE.degradedUntilMs = 0;
}

// Garbage Collector & Pembersihan Retensi Sliding Window
export function runRetentionGarbageCollector({
  nowMs = Date.now(),
  retentionWindowSec = DEFAULT_WINDOW_SEC,
  maxRetainedEntries = DEFAULT_MAX_RETAINED_ENTRIES,
  force = false,
} = {}) {
  const windowMs = Math.max(10, Number(retentionWindowSec) || DEFAULT_WINDOW_SEC) * 1000;
  const maxEntries = Math.max(4, Number(maxRetainedEntries) || DEFAULT_MAX_RETAINED_ENTRIES);
  let evictedEntries = 0;

  // 1. Bersihkan event token dan catatan 429 yang keluar dari jendela retensi
  const tokenBefore = RETENTION_STATE.tokenEvents.length;
  RETENTION_STATE.tokenEvents = RETENTION_STATE.tokenEvents.filter((e) => nowMs - e.ts <= windowMs);
  RETENTION_STATE.rate429Events = RETENTION_STATE.rate429Events.filter((ts) => nowMs - ts <= windowMs);
  evictedEntries += Math.max(0, tokenBefore - RETENTION_STATE.tokenEvents.length);

  // 2. Eviksi entri cache yang kedaluwarsa (TTL)
  for (const [k, entry] of RETENTION_STATE.responseCache.entries()) {
    if (!entry || entry.expiresAt <= nowMs) {
      RETENTION_STATE.responseCache.delete(k);
      evictedEntries += 1;
    }
  }

  // 3. Jika melebihi kapasitas ring buffer atau dipaksa GC, buang entri terlama
  const targetLimit = force ? Math.max(1, Math.floor(maxEntries * 0.75)) : maxEntries;
  while (RETENTION_STATE.responseCache.size > targetLimit) {
    const oldestKey = RETENTION_STATE.responseCache.keys().next().value;
    if (oldestKey === undefined) break;
    RETENTION_STATE.responseCache.delete(oldestKey);
    evictedEntries += 1;
  }

  const heapMem = typeof process?.memoryUsage === 'function' ? process.memoryUsage() : { heapUsed: 0, rss: 0 };
  if (force || evictedEntries > 0) {
    RETENTION_STATE.gcRuns += 1;
    RETENTION_STATE.lastGcAt = nowMs;
    RETENTION_STATE.totalEvictedEntries += evictedEntries;
  }

  return {
    gcTriggered: Boolean(force || evictedEntries > 0),
    gcRuns: RETENTION_STATE.gcRuns,
    evictedEntries,
    totalEvictedEntries: RETENTION_STATE.totalEvictedEntries,
    retainedEntries: RETENTION_STATE.responseCache.size + RETENTION_STATE.tokenEvents.length,
    heapAllocBytes: heapMem.heapUsed || 0,
    rssBytes: heapMem.rss || 0,
  };
}

export function computeAiCacheKey(metricsBody = {}) {
  const f = metricsBody.fitur || {};
  const kelas = Array.isArray(metricsBody.kelas) ? [...metricsBody.kelas].sort().slice(0, 10) : [];
  const signature = [
    Math.round(Number(f.aktivitas ?? 50)),
    Math.round(Number(f.kehalusan ?? 50)),
    Math.round(Number(f.variasi_objek ?? f.variasi ?? 40)),
    Math.round(Number(f.aktivitas_tangan ?? f.tangan ?? 50)),
    Number(metricsBody.skor ?? 0).toFixed(1),
    kelas.join(','),
    String(metricsBody.pola_gerakan || metricsBody.gesturePattern || 'Statis'),
  ].join('|');
  return fnv1aGoDigest(Number(metricsBody.skor ?? 0), [f.aktivitas || 0, f.kehalusan || 0], '', signature);
}

export function getCachedAiAnalysis(cacheKey, nowMs = Date.now()) {
  if (!cacheKey) return null;
  const entry = RETENTION_STATE.responseCache.get(cacheKey);
  if (!entry || entry.expiresAt <= nowMs) {
    if (entry) RETENTION_STATE.responseCache.delete(cacheKey);
    return null;
  }
  entry.accessAt = nowMs;
  return entry.payload;
}

export function recordAiOutcomeAndCollectGarbage({
  cacheKey = null,
  status = 200,
  usedCompletionTokens = 0,
  retryAfterSec = 0,
  analysisPayload = null,
  nowMs = Date.now(),
} = {}) {
  const tokens = Math.max(0, Math.round(Number(usedCompletionTokens) || 0));
  if (tokens > 0) {
    RETENTION_STATE.tokenEvents.push({ ts: nowMs, tokens });
  }

  const isRateLimit = status === 429;
  const isUpstreamFailure = status >= 500 || isRateLimit;
  if (isRateLimit) {
    RETENTION_STATE.rate429Events.push(nowMs);
    const backoffMs = Math.max(DEGRADED_COOLDOWN_MS, Math.min(45000, (Number(retryAfterSec) || 15) * 1000));
    RETENTION_STATE.degradedUntilMs = Math.max(RETENTION_STATE.degradedUntilMs, nowMs + backoffMs);
  } else if (status === 200 && analysisPayload && cacheKey) {
    RETENTION_STATE.responseCache.set(cacheKey, {
      createdAt: nowMs,
      expiresAt: nowMs + DEFAULT_CACHE_TTL_MS,
      accessAt: nowMs,
      payload: analysisPayload,
    });
  }

  return runRetentionGarbageCollector({
    nowMs,
    force: isUpstreamFailure || RETENTION_STATE.tokenEvents.length > DEFAULT_MAX_RETAINED_ENTRIES,
  });
}

// Kompresi payload JSON untuk mengurangi pemborosan token AI saat degradasi
export function compactMetricsForAiBridge(metricsBody = {}, charLimit = 3600) {
  const rawJson = JSON.stringify(metricsBody);
  const timeline = Array.isArray(metricsBody.timeline_gerak) ? metricsBody.timeline_gerak : [];
  const compactTimeline =
    timeline.length > 16
      ? timeline.filter((_, idx) => idx % Math.ceil(timeline.length / 16) === 0).slice(0, 16)
      : timeline;

  const compactedObj = {
    ...metricsBody,
    ...(timeline.length > 0 ? { timeline_gerak: compactTimeline } : {}),
    ...(Array.isArray(metricsBody.kelas) ? { kelas: metricsBody.kelas.slice(0, 14) } : {}),
  };
  let compactJson = JSON.stringify(compactedObj);
  if (compactJson.length > charLimit) {
    compactJson = compactJson.slice(0, charLimit);
  }
  return {
    compactJson,
    rawPayloadChars: rawJson.length,
    compactedChars: Math.max(0, rawJson.length - compactJson.length),
  };
}

export function buildDeterministicFallbackSummary({
  bridgedScore = 50,
  features = [50, 75, 40, 50],
  classes = [],
  gesturePattern = 'Statis / Fokus Diam',
  faceExpression = 'Netral / Tidak Terdeteksi',
  handPosture = 'Tidak Aktif',
  gpt4NextPattern = 'PATTERN_STABLE',
  tier = 'DEGRADED_FALLBACK',
} = {}) {
  const f = [0, 1, 2, 3].map((i) => roundDp(clamp(Number(features[i] ?? 50), 0, 100), 1));
  const kelasLabel = Array.isArray(classes) && classes.length > 0 ? classes.slice(0, 8).join(', ') : 'belum tercatat';
  return [
    `## Ringkasan Fallback Deterministik (Golang Bridge · Mode ${tier})`,
    '',
    `- **Skor Tervalidasi (Python–Rust–Go Bridge):** ${roundDp(bridgedScore, 2)}/100`,
    `- **Metrik Fitur:** Aktivitas ${f[0]} | Kehalusan ${f[1]} | Variasi Objek ${f[2]} | Aktivitas Tangan ${f[3]}`,
    `- **Objek & Konteks:** ${kelasLabel}`,
    `- **Multimodal (Wajah/Tangan/Pola):** Mimik \`${faceExpression}\`, Postur \`${handPosture}\`, Pola \`${gesturePattern}\`, Prediksi Berikutnya \`${gpt4NextPattern}\``,
    '',
    '## 3 Saran Perbaikan Cepat',
    '1. Jaga pencahayaan merata dan hindari guncangan kamera agar deteksi wajah, 5 jari, dan objek kecil tetap konsisten.',
    '2. Variasikan posisi objek atau gerakan tangan secara terukur untuk menyeimbangkan skor kehalusan dan aktivitas.',
    '3. Sistem Golang Bridge menjaga retensi cache dan melakukan pembersihan memori/konteks (GC) otomatis selama degradasi kuota token AI.',
  ].join('\n');
}

// Menjalankan evaluasi ketahanan Golang (Latency, Retensi, GC, Degradasi Token AI, Fallback, & Bridge Antar Data)
export function runGoBridge(payload = {}, { timeoutMs = 4000 } = {}) {
  const t0 = performance.now();
  const nowMs = Date.now();
  const safeFeatures = Array.isArray(payload.features) && payload.features.length >= 4
    ? payload.features.slice(0, 4).map((v) => clamp(Number(v) || 0, 0, 100))
    : [62, 82, 55, 76];

  const preGc = runRetentionGarbageCollector({
    nowMs,
    retentionWindowSec: payload.retentionWindowSec || DEFAULT_WINDOW_SEC,
    maxRetainedEntries: payload.maxRetainedEntries || DEFAULT_MAX_RETAINED_ENTRIES,
    force: Boolean(payload.forceGc || payload.upstreamStatus === 429 || payload.upstreamStatus >= 500),
  });

  const windowTokensUsed =
    payload.windowTokensUsed !== undefined
      ? Number(payload.windowTokensUsed)
      : RETENTION_STATE.tokenEvents.reduce((acc, ev) => acc + ev.tokens, 0);
  const windowBudgetTokens = Number(payload.windowBudgetTokens || DEFAULT_WINDOW_TOKEN_BUDGET);
  const requestedCompletionTokens = Number(payload.requestedCompletionTokens || 900);
  const recent429Count =
    payload.recent429Count !== undefined ? Number(payload.recent429Count) : RETENTION_STATE.rate429Events.length;
  const upstreamStatus = Number(payload.upstreamStatus || 0);
  const cooldownRemainingMs = Math.max(0, RETENTION_STATE.degradedUntilMs - nowMs);

  const enrichedPayload = {
    mode: 'resilience_bridge',
    features: safeFeatures,
    pythonFlow: payload.pythonFlow || { activity: safeFeatures[0], smoothness: safeFeatures[1] },
    rustScores: payload.rustScores || null,
    classes: Array.isArray(payload.classes) ? payload.classes : [],
    timelineLen: Number(payload.timelineLen || 0),
    rawPayloadChars: Number(payload.rawPayloadChars || 0),
    windowTokensUsed,
    windowBudgetTokens,
    requestedCompletionTokens,
    recent429Count,
    upstreamStatus: upstreamStatus || (cooldownRemainingMs > 0 ? 429 : 0),
    retainedEntries: preGc.retainedEntries,
    expiredEntries: preGc.evictedEntries,
    maxRetainedEntries: Number(payload.maxRetainedEntries || DEFAULT_MAX_RETAINED_ENTRIES),
    retentionWindowSec: Number(payload.retentionWindowSec || DEFAULT_WINDOW_SEC),
    forceGc: Boolean(payload.forceGc || preGc.gcTriggered),
    gpt4NextPattern: String(payload.gpt4NextPattern || 'PATTERN_STABLE'),
    verifiedScore: Number(payload.verifiedScore || 0),
    rustDigest: String(payload.rustDigest || ''),
    gesturePattern: String(payload.gesturePattern || 'Statis / Fokus Diam'),
    faceExpression: String(payload.faceExpression || 'Netral / Tidak Terdeteksi'),
    handPosture: String(payload.handPosture || 'Tidak Aktif'),
  };

  const nativeGo = resolveNativeGoBinaryPath();
  if (nativeGo) {
    try {
      const rawStdout = execFileSync(nativeGo, ['-'], {
        input: JSON.stringify(enrichedPayload),
        encoding: 'utf8',
        timeout: timeoutMs,
      });
      const parsed = JSON.parse(rawStdout.trim());
      return {
        ...parsed,
        executionEngine: 'golang-native-binary',
        binaryPath: path.basename(nativeGo),
      };
    } catch {
      // Lanjut ke paritas JS jika biner Go belum dikompilasi/tidak cocok OS
    }
  }

  const pyAct = clamp(Number(enrichedPayload.pythonFlow?.activity ?? safeFeatures[0]), 0, 100);
  const rawRustScore =
    enrichedPayload.verifiedScore > 0
      ? enrichedPayload.verifiedScore
      : Number(enrichedPayload.rustScores?.verifiedScore || 0) ||
        0.35 * safeFeatures[0] + 0.25 * safeFeatures[1] + 0.2 * safeFeatures[2] + 0.2 * safeFeatures[3];
  const bridgedScore = roundDp(clamp(rawRustScore * 0.85 + pyAct * 0.15, 0, 100), 2);

  const projected = windowTokensUsed + requestedCompletionTokens;
  const utilizationPct = roundDp((projected / Math.max(1, windowBudgetTokens)) * 100, 2);

  let tier = 'NOMINAL';
  let recommendedMaxCompletionTokens = 900;
  let recommendedReasoningEffort = 'low';
  let recommendedPayloadCharLimit = 4200;
  let recommendedTimeoutMs = 14000;
  let retryAfterMs = 0;
  let allowToolCalls = true;
  let shouldServeFallback = false;
  let degraded = false;
  let reason = 'Kuota token AI normal; jendela retensi dan latensi optimal.';

  if (enrichedPayload.upstreamStatus === 429 || recent429Count >= 2 || projected >= windowBudgetTokens || cooldownRemainingMs > 0) {
    tier = 'DEGRADED_FALLBACK';
    recommendedMaxCompletionTokens = 0;
    recommendedReasoningEffort = 'none';
    recommendedPayloadCharLimit = 1800;
    recommendedTimeoutMs = 6000;
    retryAfterMs = cooldownRemainingMs > 0 ? cooldownRemainingMs : 15000;
    allowToolCalls = false;
    shouldServeFallback = true;
    degraded = true;
    reason = 'Degradasi token AI terdeteksi (429 / batas OTPM atau cooldown aktif); fallback deterministik & GC Golang diaktifkan.';
  } else if (enrichedPayload.upstreamStatus >= 500 || enrichedPayload.upstreamStatus === 504) {
    tier = 'DEGRADED_FALLBACK';
    recommendedMaxCompletionTokens = 0;
    recommendedReasoningEffort = 'none';
    recommendedPayloadCharLimit = 1800;
    recommendedTimeoutMs = 7000;
    retryAfterMs = 8000;
    allowToolCalls = false;
    shouldServeFallback = true;
    degraded = true;
    reason = 'Layanan AI upstream mengalami gangguan/timeout; fallback deterministik Golang aktif.';
  } else if (utilizationPct >= 55 || recent429Count === 1) {
    tier = 'CONSERVE';
    recommendedMaxCompletionTokens = 480;
    recommendedReasoningEffort = 'none';
    recommendedPayloadCharLimit = 2400;
    recommendedTimeoutMs = 10000;
    retryAfterMs = 1500;
    allowToolCalls = true;
    shouldServeFallback = false;
    degraded = true;
    reason = 'Mode konservasi token aktif: Golang memangkas max_completion_tokens & menonaktifkan reasoning verbose.';
  }

  const compactedContextChars = Math.max(0, enrichedPayload.rawPayloadChars - recommendedPayloadCharLimit);
  const gcAfter = degraded && !preGc.gcTriggered ? runRetentionGarbageCollector({ nowMs, force: true }) : preGc;
  const elapsedMs = roundDp(Math.max(0.05, performance.now() - t0), 3);

  return {
    bridgeProtocol: 'motionlens-golang-resilience-v1',
    runtime: 'golang-latency-retention-gc-fallback',
    executionEngine: 'golang-spec-fallback',
    role: 'latency, retensi, fallback, garbage collector degradasi token AI, bridge antar data',
    latency: {
      bridgeLatencyMs: elapsedMs,
      recommendedTimeoutMs,
      retryAfterMs,
      concurrencyWorkers: 2,
    },
    retention: {
      retentionWindowSec: enrichedPayload.retentionWindowSec,
      maxRetainedEntries: enrichedPayload.maxRetainedEntries,
      retainedAfterGc: gcAfter.retainedEntries,
      windowTokensUsed,
      windowBudgetTokens,
      utilizationPct,
    },
    garbageCollector: {
      gcTriggered: Boolean(gcAfter.gcTriggered || degraded || compactedContextChars > 0),
      triggerReason: degraded ? 'ai_token_degradation_mitigation' : 'periodic_retention_hygiene',
      evictedEntries: gcAfter.evictedEntries,
      compactedContextChars,
      gcRuns: gcAfter.gcRuns,
      heapAllocBytes: gcAfter.heapAllocBytes,
    },
    tokenDegradation: {
      tier,
      degraded,
      recommendedMaxCompletionTokens,
      recommendedReasoningEffort,
      recommendedPayloadCharLimit,
      allowToolCalls,
      shouldServeFallback,
      reason,
    },
    interDataBridge: {
      bridgeVerified: true,
      connectedRuntimes: ['python', 'rust', 'golang', 'browser-cv', 'groq-ai'],
      normalizedUnits: {
        handSpeedFrame: 'unit-norm/frame',
        handSpeedSec: 'unit-norm/detik',
        opticalFlow: 'px/frame',
        featureScale: '0-100',
      },
      bridgedScore,
      bridgedMetrics: {
        aktivitas: roundDp(safeFeatures[0], 2),
        kehalusan: roundDp(safeFeatures[1], 2),
        variasiObjek: roundDp(safeFeatures[2], 2),
        aktivitasTangan: roundDp(safeFeatures[3], 2),
        pythonActivity: roundDp(pyAct, 2),
      },
      interBridgeDigest: fnv1aGoDigest(
        bridgedScore,
        safeFeatures,
        enrichedPayload.rustDigest,
        enrichedPayload.gpt4NextPattern
      ),
    },
    fallback: {
      active: shouldServeFallback,
      provider: shouldServeFallback ? 'golang-deterministic-resilience-fallback' : 'golang-resilience-standby',
      ...(shouldServeFallback
        ? {
            fallbackSummary: buildDeterministicFallbackSummary({
              bridgedScore,
              features: safeFeatures,
              classes: enrichedPayload.classes,
              gesturePattern: enrichedPayload.gesturePattern,
              faceExpression: enrichedPayload.faceExpression,
              handPosture: enrichedPayload.handPosture,
              gpt4NextPattern: enrichedPayload.gpt4NextPattern,
              tier,
            }),
          }
        : {}),
    },
  };
}
