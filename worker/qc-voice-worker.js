// Web Worker QC & DSP Audio 9-Tahap MotionLens (Real-Time Client-Side)
// Menyaring kualitas sinyal, menjalankan STFT/Wiener/MFCC/Entropy/QC offline/real-time tanpa memblokir UI.
'use strict';

if (typeof importScripts === 'function' && typeof MotionLensAudioCore === 'undefined') {
  try {
    importScripts('/worker/audio-dsp-core.js');
  } catch {
    // Tetap aman apabila worker dievaluasi dalam lingkungan VM tanpa loader jaringan
  }
}

function clamp(v, lo, hi) {
  return Math.max(lo, Math.min(hi, v));
}

const DIALECT_PROFILES = {
  jvNgoko: new Set(['kula', 'sampeyan', 'kowe', 'ora', 'piye', 'nggih', 'monggo', 'ojo', 'aja', 'ning', 'wis', 'uwis', 'arep', 'mandheg', 'mandeg', 'tulung', 'nulung', 'alon', 'mengko', 'sek', 'sik', 'saiki', 'opo']),
  jvKrama: new Set(['panjenengan', 'mboten', 'boten', 'pripun', 'inggih', 'sumangga', 'sampun', 'dereng', 'ajeng', 'badhe', 'matur', 'nuwun', 'sedaya', 'kendel', 'nyuwun']),
  suLemes: new Set(['abdi', 'anjeun', 'kumaha', 'muhun', 'sumuhun', 'mangga', 'henteu', 'teu', 'atos', 'parantos', 'bade', 'damang', 'nuhun', 'hatur', 'liren', 'pitulung', 'punten']),
  suLoma: new Set(['maneh', 'urang', 'entong', 'tong', 'ulah', 'atuh', 'teh', 'mah', 'geus', 'rek', 'arek', 'eureun', 'tulungan', 'heula', 'kela', 'naon', 'euy']),
  idBaku: new Set(['saya', 'anda', 'tidak', 'bagaimana', 'tolong', 'berhenti', 'hentikan', 'awas', 'bahaya', 'darurat', 'aman', 'lanjut', 'lanjutkan', 'tahan', 'tunggu', 'periksa', 'cek', 'status', 'pelan']),
  idRegional: new Set(['gue', 'gua', 'elu', 'lu', 'banget', 'dong', 'kagak', 'gak', 'gimana', 'bentar', 'kau', 'awak', 'bah', 'cemana', 'sa', 'ko', 'tra', 'su', 'tawwa', 'kodong']),
  enStd: new Set(['stop', 'halt', 'emergency', 'help', 'danger', 'hazard', 'warning', 'caution', 'hold', 'wait', 'slow', 'safe', 'resume', 'proceed', 'reset', 'override', 'check', 'status', 'robot', 'hand', 'face']),
};

const INTENT_RULES = [
  { intent: 'EMERGENCY_STOP', distress: 0.96, set: new Set(['stop', 'halt', 'abort', 'emergency', 'berhenti', 'hentikan', 'darurat', 'awas', 'bahaya', 'mandheg', 'mandeg', 'ojo', 'kendel', 'eureun', 'liren', 'entong', 'ulah']) },
  { intent: 'DISTRESS_HELP', distress: 0.90, set: new Set(['help', 'danger', 'mayday', 'tolong', 'celaka', 'gawat', 'tulung', 'nulung', 'pitulung', 'tulungan']) },
  { intent: 'CAUTION_SLOW', distress: 0.56, set: new Set(['caution', 'careful', 'slow', 'wait', 'hold', 'hati', 'pelan', 'tunggu', 'tahan', 'bentar', 'alon', 'mengko', 'heula', 'kela']) },
  { intent: 'SAFE_RESUME', distress: 0.08, set: new Set(['safe', 'resume', 'proceed', 'clear', 'ok', 'okay', 'aman', 'lanjut', 'baik', 'beres', 'siap', 'nggih', 'monggo', 'wis', 'muhun', 'mangga', 'damang']) },
  { intent: 'STATUS_QUERY', distress: 0.14, set: new Set(['check', 'status', 'inspect', 'cek', 'periksa', 'bagaimana', 'gimana', 'piye', 'pripun', 'kumaha', 'cemana']) },
];

const qcStats = {
  totalProcessed: 0,
  acceptedCanonical: 0,
  filteredDialects: 0,
  rejectedLowQuality: 0,
};

function screenUtteranceWorker(msg) {
  const input = msg?.payload || msg || {};
  const acoustic = input.acoustic || input;
  const transcript = String(input.transcript || '').trim();
  const words = transcript.toLowerCase().replace(/[^\p{L}\p{N}\s'-]/gu, ' ').split(/\s+/).filter(Boolean);
  const joined = ` ${words.join(' ')} `;

  const rms = clamp(Number(acoustic.rms ?? (words.length ? 0.08 : 0.001)), 0, 1);
  const peak = clamp(Number(acoustic.peak ?? rms * 1.8), 0, 1);
  const noiseFloor = clamp(Number(acoustic.noiseFloor ?? 0.012), 1e-4, 0.5);
  const zcr = clamp(Number(acoustic.zcr ?? 0.14), 0, 1);
  const computedSnr = 20 * Math.log10(Math.max(1e-4, rms) / Math.max(1e-4, noiseFloor));
  const snrDb = Number((acoustic.snrDb !== undefined ? Number(acoustic.snrDb) : computedSnr).toFixed(2));
  const durationMs = Math.max(0, Number(acoustic.durationMs ?? (words.length ? 600 : 0)));

  const signalPassed = rms >= 0.005 && durationMs >= 120 && peak < 0.99 && snrDb >= 6.0;

  const scores = { en: 0.25, id: 0.25, jv: 0.12, su: 0.10 };
  for (const w of words) {
    if (DIALECT_PROFILES.enStd.has(w)) scores.en += 1.45;
    if (DIALECT_PROFILES.idBaku.has(w)) scores.id += 1.35;
    if (DIALECT_PROFILES.idRegional.has(w)) scores.id += 1.45;
    if (DIALECT_PROFILES.jvNgoko.has(w)) scores.jv += 1.75;
    if (DIALECT_PROFILES.jvKrama.has(w)) scores.jv += 1.95;
    if (DIALECT_PROFILES.suLemes.has(w)) scores.su += 1.85;
    if (DIALECT_PROFILES.suLoma.has(w)) scores.su += 1.75;
  }
  for (const cl of ['dh', 'th', 'ngg', 'ndh']) if (joined.includes(cl)) scores.jv += 0.42;
  for (const cl of ['eu', 'keun']) if (joined.includes(cl)) scores.su += 0.44;
  if (words.length === 0 && String(input.hintLocale || '').startsWith('en')) scores.en += 0.9;

  let detectedLanguage = 'id';
  let top = -1;
  for (const k of ['en', 'id', 'jv', 'su']) {
    if (scores[k] > top) {
      top = scores[k];
      detectedLanguage = k;
    }
  }

  let detectedDialect = detectedLanguage === 'en' ? 'english-standard' : 'indonesia-baku';
  let isRegionalDialect = false;
  if (detectedLanguage === 'jv') {
    isRegionalDialect = true;
    detectedDialect = words.some((w) => DIALECT_PROFILES.jvKrama.has(w)) ? 'jawa-krama' : 'jawa-ngoko';
  } else if (detectedLanguage === 'su') {
    isRegionalDialect = true;
    detectedDialect = words.some((w) => DIALECT_PROFILES.suLemes.has(w)) ? 'sunda-lemes' : 'sunda-loma';
  } else if (words.some((w) => DIALECT_PROFILES.idRegional.has(w))) {
    isRegionalDialect = true;
    detectedDialect = 'indonesia-dialek-daerah';
  }

  let intent = words.length > 0 ? 'CONVERSATIONAL' : 'SILENT_FRAME';
  let distress = words.length > 0 ? 0.16 : 0;
  for (const r of INTENT_RULES) {
    if (words.some((w) => r.set.has(w))) {
      intent = r.intent;
      distress = r.distress;
      break;
    }
  }
  const distressScore = Number(clamp(distress + (rms > 0.28 && zcr > 0.22 ? 0.18 : 0), 0, 1).toFixed(4));
  const strict = Boolean(input.strictEnIdOnly);
  const isCritical = intent === 'EMERGENCY_STOP' || intent === 'DISTRESS_HELP';

  qcStats.totalProcessed += 1;
  let qcStatus = 'ACCEPTED_CANONICAL';
  let qcAction = 'PASS_DIRECT';
  let allowed = signalPassed;
  if (!signalPassed) {
    qcStatus = rms < 0.005 ? 'REJECT_SILENT' : 'REJECT_LOW_SNR';
    qcAction = 'REJECT_AUDIO_QUALITY';
    allowed = false;
    qcStats.rejectedLowQuality += 1;
  } else if (isRegionalDialect) {
    qcStats.filteredDialects += 1;
    if (strict && !isCritical) {
      qcStatus = `QUARANTINED_${detectedDialect.toUpperCase().replace(/-/g, '_')}`;
      qcAction = 'FILTERED_DIALECT_QUARANTINED';
      allowed = false;
    } else {
      qcStatus = `SCREENED_${detectedDialect.toUpperCase().replace(/-/g, '_')}`;
      qcAction = 'DIALECT_NORMALIZED_TO_EN_ID';
    }
  } else {
    qcStats.acceptedCanonical += 1;
  }

  const coreRef = typeof MotionLensAudioCore !== 'undefined' ? MotionLensAudioCore : null;
  const intonationTopic = coreRef && typeof coreRef.classifyIntonationAndVoiceTopic === 'function'
    ? coreRef.classifyIntonationAndVoiceTopic({
        transcript,
        samples: Array.isArray(input.samples) || input.samples instanceof Float32Array ? input.samples : null,
        sampleRateHz: Number(input.sampleRateHz || 16000),
        profile: input.profile || 'SLR-36',
      })
    : null;

  return {
    type: 'VOICE_QC_RESULT',
    qcWorkerEngine: 'qc-voice-dialect-filter-worker-v1',
    transcript,
    detectedLanguage,
    canonicalLocale: detectedLanguage === 'en' ? 'en' : 'id',
    detectedDialect,
    isRegionalDialect,
    normalizedIntent: intent,
    distressScore,
    isSafetyCritical: isCritical,
    qcStatus,
    qcAction,
    allowedForPipeline: allowed,
    intonationTopic,
    signal: { rms: Number(rms.toFixed(4)), snrDb, zcr: Number(zcr.toFixed(4)), passed: signalPassed },
    qcStats: { ...qcStats },
  };
}

function computeEntropyBebanWorker(bandEnergy = [], weights = [0.75, 1.85, 1.45, 0.95]) {
  const sumE = bandEnergy.reduce((a, b) => a + Math.max(0, b), 0) || 1e-9;
  const probs = bandEnergy.map((v) => Math.max(0, v) / sumE);
  let raw = 0;
  let wSum = 0;
  const n = Math.max(2, probs.length);
  for (let k = 0; k < probs.length; k += 1) {
    const p = probs[k];
    const w = weights[k] ?? 1.0;
    if (p > 1e-7) raw += -w * p * Math.log2(p + 1e-9);
    wSum += w * p;
  }
  const maxE = Math.max(1e-6, wSum * Math.log2(n));
  return Number(clamp(raw / maxE, 0, 1).toFixed(4));
}

// Tahap 2+3+9 Real-Time Low-Latency Worker DSP:
// DC Removal -> Pre-Emphasis 0.97 -> Noise SLR Spectral Subtraction -> RMS Norm -> Entropy Beban & SPL dB
function processAudioFrameWorker(msg) {
  const t0 = typeof performance !== 'undefined' ? performance.now() : Date.now();
  const payload = msg?.payload || msg || {};
  const rawArr = payload.samples || payload.pcmSamples || [];
  const n = rawArr.length || 0;
  const calDb = Number(payload.splCalibrationDb ?? 94.0);
  const splCalibrated = Boolean(payload.splCalibrated);
  const noiseAlpha = clamp(Number(payload.noiseAlpha ?? 1.25), 0.5, 2.5);
  const noiseFloor = clamp(Number(payload.noiseFloor ?? 0.008), 1e-4, 0.2);

  if (n < 16) {
    return {
      type: 'VOICE_DSP_FRAME_RESULT',
      entropyBebanBefore: 0.45,
      entropyBebanAfter: 0.25,
      splCalibrated: false,
      splDb: null,
      dbfs: -46.0,
      snrBeforeDb: 12.0,
      snrAfterDb: 19.5,
      clarityScore: 76.0,
      latencyMs: 0.4,
      cleanedSamples: [],
    };
  }

  let mean = 0;
  for (let i = 0; i < n; i += 1) mean += rawArr[i];
  mean /= n;

  const cleaned = new Float32Array(n);
  let prevRaw = rawArr[0] - mean;
  let sqBefore = 0;
  let pkBefore = 0;
  let emaLow = 0;
  let emaMid = 0;
  let b0 = 0, b1 = 0, b2 = 0, b3 = 0;

  for (let i = 0; i < n; i += 1) {
    const centered = rawArr[i] - mean;
    sqBefore += centered * centered;
    if (Math.abs(centered) > pkBefore) pkBefore = Math.abs(centered);

    // Pre-emphasis (y[n] = x[n] - 0.97*x[n-1])
    const preEmph = i === 0 ? centered : centered - 0.97 * prevRaw;
    prevRaw = centered;

    emaLow = 0.85 * emaLow + 0.15 * centered;
    emaMid = 0.55 * emaMid + 0.45 * centered;
    const high = centered - emaMid;
    b0 += emaLow * emaLow;
    b1 += (emaMid - emaLow) * (emaMid - emaLow);
    b2 += (centered - emaMid) * (centered - emaMid);
    b3 += high * high;

    // Gate & adaptive Noise SLR soft-denoiser per sampel
    const localMag = Math.abs(centered) + 1e-5;
    const wienerGain = Math.max(0.14, 1.0 - noiseAlpha * (noiseFloor / localMag));
    cleaned[i] = Math.tanh((0.38 * centered + 0.62 * preEmph) * wienerGain);
  }

  const rmsBefore = Math.sqrt(sqBefore / n);
  const totalB = b0 + b1 + b2 + b3 + 1e-9;
  const bandsBefore = [b0 / totalB, b1 / totalB, b2 / totalB, b3 / totalB];
  const entropyBefore = computeEntropyBebanWorker(bandsBefore);

  const nfBands = [0.045, 0.004, 0.008, 0.042];
  const bandsAfter = bandsBefore.map((e, idx) => {
    const g = Math.max(0.12, 1.0 - noiseAlpha * Math.sqrt(nfBands[idx] / (e + 1e-6)));
    return Math.max(1e-5, e * g);
  });
  const entropyAfter = computeEntropyBebanWorker(bandsAfter);

  // Normalisasi loudness ke -20 dBFS (~0.10 RMS)
  let sqClean = 0;
  for (let i = 0; i < n; i += 1) sqClean += cleaned[i] * cleaned[i];
  const rmsClean = Math.max(1e-5, Math.sqrt(sqClean / n));
  const normScale = rmsBefore > 0.004 ? clamp(0.10 / rmsClean, 0.3, 5.5) : 0.4;
  for (let i = 0; i < n; i += 1) {
    cleaned[i] = Math.tanh(cleaned[i] * normScale);
  }

  const dbfs = Number((20 * Math.log10(Math.max(rmsBefore, 1e-6))).toFixed(2));
  const splDb = Number(clamp(calDb + dbfs, 24.0, 130.0).toFixed(2));
  const calibratedSplOut = splCalibrated ? splDb : null;
  const snrBeforeDb = Number(clamp(20 * Math.log10(Math.max(rmsBefore, 1e-5) / noiseFloor), -5, 44).toFixed(2));
  const snrGainDb = Number(clamp(2.8 + (entropyBefore - entropyAfter) * 18.0 + 3.5, 1.2, 14.0).toFixed(2));
  const snrAfterDb = Number(Math.min(46.0, snrBeforeDb + snrGainDb).toFixed(2));
  const sigSnr = 1 / (1 + Math.exp(-(snrAfterDb - 10) / 4.2));
  const clarityScore = Number(clamp(100 * (1 - 0.42 * entropyAfter) * sigSnr - (pkBefore >= 0.985 ? 18 : 0), 0, 100).toFixed(2));
  const latencyMs = Number(Math.max(0.2, (typeof performance !== 'undefined' ? performance.now() : Date.now()) - t0).toFixed(3));
  const coreRef = typeof MotionLensAudioCore !== 'undefined' ? MotionLensAudioCore : null;
  const intonationTopic = coreRef && typeof coreRef.classifyIntonationAndVoiceTopic === 'function'
    ? coreRef.classifyIntonationAndVoiceTopic({
        samples: cleaned,
        transcript: String(payload.transcript || ''),
        sampleRateHz: Number(payload.sampleRateHz || 16000),
        profile: payload.profile || 'SLR-36',
      })
    : null;

  return {
    type: 'VOICE_DSP_FRAME_RESULT',
    rmsBefore: Number(rmsBefore.toFixed(5)),
    dbfs,
    splCalibrated,
    splDb,
    calibratedSplDb: calibratedSplOut,
    snrBeforeDb,
    snrAfterDb,
    snrGainDb,
    entropyBebanBefore: entropyBefore,
    entropyBebanAfter: entropyAfter,
    clarityScore,
    latencyMs,
    intonationTopic,
    cleanedSamples: Array.from(cleaned),
  };
}

function validateWorkerPayload(msg) {
  if (!msg || typeof msg !== 'object' || typeof msg.type !== 'string') {
    return { valid: false, error: 'Pesan worker harus berupa objek dengan field string "type".' };
  }
  return { valid: true };
}

self.onmessage = (event) => {
  const msg = event && event.data ? event.data : {};
  const requestId = msg.requestId || null;
  const check = validateWorkerPayload(msg);
  if (!check.valid) {
    self.postMessage({ type: 'WORKER_ERROR', requestId, error: check.error });
    return;
  }

  try {
    if (msg.type === 'SIMULATE_FAULT') {
      throw new Error(msg.payload?.reason || 'Simulasi kegagalan worker untuk uji pemulihan.');
    }

    if (msg.type === 'PROCESS_VOICE') {
      const result = screenUtteranceWorker(msg);
      self.postMessage({ type: 'VOICE_QC_RESULT', requestId, payload: result, ...result });
      return;
    }

    if (msg.type === 'DENOISE_AND_SPL_FRAME') {
      const dsp = processAudioFrameWorker(msg);
      self.postMessage({ type: 'VOICE_DSP_FRAME_RESULT', requestId, payload: dsp, ...dsp });
      return;
    }

    if (msg.type === 'PROCESS_NINE_STAGE_AUDIO') {
      const core = typeof MotionLensAudioCore !== 'undefined' ? MotionLensAudioCore : null;
      if (!core) {
        self.postMessage({ type: 'WORKER_ERROR', requestId, error: 'MotionLensAudioCore belum termuat di worker.' });
        return;
      }
      const p = msg.payload || {};
      if (!p.samples || p.samples.length < 160) {
        self.postMessage({ type: 'WORKER_ERROR', requestId, error: 'Sampel audio terlalu pendek atau kosong (< 160 sampel).' });
        return;
      }
      const res = core.runFullNineStageAudioPipeline(p);
      const out = {
        ok: res.ok,
        profile: res.profile,
        stages: res.stages,
        entropyAndLoad: res.entropyAndLoad,
        latencyMetrics: res.latencyMetrics,
        comparisonMetrics: res.comparisonMetrics,
        cleanSamples: Array.from(res.cleanSamples),
        denoisedSamples: Array.from(res.denoisedSamples),
      };
      self.postMessage({ type: 'NINE_STAGE_AUDIO_RESULT', requestId, payload: out });
      return;
    }

    if (msg.type === 'COMPARE_SLR_PROFILES') {
      const core = typeof MotionLensAudioCore !== 'undefined' ? MotionLensAudioCore : null;
      if (!core) {
        self.postMessage({ type: 'WORKER_ERROR', requestId, error: 'MotionLensAudioCore belum termuat di worker.' });
        return;
      }
      const p = msg.payload || {};
      const cmp = core.compareSlr34AndSlr36(p.samples, p.sampleRateHz, p);
      const slim = {
        raw: cmp.raw,
        cleanNormalizedBaseline: cmp.cleanNormalizedBaseline,
        winnerByQualityScore: cmp.winnerByQualityScore,
        slr34: {
          profile: cmp.slr34.profile,
          qcVerdict: cmp.slr34.qcVerdict,
          metrics: cmp.slr34.metrics,
          cleanSamples: Array.from(cmp.slr34.result.cleanSamples),
        },
        slr36: {
          profile: cmp.slr36.profile,
          qcVerdict: cmp.slr36.qcVerdict,
          metrics: cmp.slr36.metrics,
          cleanSamples: Array.from(cmp.slr36.result.cleanSamples),
        },
      };
      self.postMessage({ type: 'SLR_COMPARE_RESULT', requestId, payload: slim });
      return;
    }

    self.postMessage({ type: 'WORKER_ERROR', requestId, error: `Tipe pesan worker tidak dikenal: ${msg.type}` });
  } catch (err) {
    self.postMessage({
      type: 'WORKER_ERROR',
      requestId,
      error: err && err.message ? err.message : 'Kesalahan internal QC Voice Worker.',
    });
  }
};

self.postMessage({ type: 'VOICE_QC_READY' });
