// Web Worker QC Suara MotionLens (Real-Time Client-Side)
// Menyaring kualitas sinyal mikrofon & dialek (Jawa, Sunda, Indonesia dialek daerah, serta English/Indonesia baku).
'use strict';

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
    signal: { rms: Number(rms.toFixed(4)), snrDb, zcr: Number(zcr.toFixed(4)), passed: signalPassed },
    qcStats: { ...qcStats },
  };
}

self.onmessage = (event) => {
  const msg = event.data || {};
  if (msg.type === 'PROCESS_VOICE') {
    const result = screenUtteranceWorker(msg);
    self.postMessage({ type: 'VOICE_QC_RESULT', payload: result, ...result });
  }
};

self.postMessage({ type: 'VOICE_QC_READY' });
