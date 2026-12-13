// Modul Quality Control (QC) Suara & Penyaringan Dialek Daerah (Jawa, Sunda, Indonesia Berdialek, & English)
// Berjalan di QC Worker client-side maupun server backend sebelum masuk ke pipeline ML/RL & HazardBot.

function clamp(v, lo, hi) {
  return Math.max(lo, Math.min(hi, v));
}

function roundDp(v, dp = 4) {
  const f = 10 ** dp;
  return Math.round(v * f) / f;
}

const DIALECT_PROFILES = {
  jv: {
    ngoko: [
      'kula', 'aku', 'sampeyan', 'kowe', 'ora', 'ra', 'piye', 'nggih', 'iyo', 'monggo',
      'ojo', 'aja', 'ning', 'wis', 'uwis', 'arep', 'mandheg', 'mandeg', 'tulung', 'nulung',
      'alon', 'mengko', 'sek', 'sik', 'saiki', 'ana', 'opo', 'ngene', 'ngono', 'meneh',
    ],
    krama: [
      'panjenengan', 'mboten', 'boten', 'pripun', 'kadospundi', 'inggih', 'sumangga', 'sampun',
      'dereng', 'ajeng', 'badhe', 'matur', 'nuwun', 'sedaya', 'kendel', 'nyuwun', 'pangapunten',
    ],
    clusters: ['dh', 'th', 'ngg', 'ndh', 'ny', 'mb', 'nd'],
  },
  su: {
    lemes: [
      'abdi', 'anjeun', 'kumaha', 'muhun', 'sumuhun', 'mangga', 'henteu', 'teu', 'atos',
      'parantos', 'bade', 'damang', 'nuhun', 'hatur', 'liren', 'pitulung', 'punten', 'sareng',
    ],
    loma: [
      'maneh', 'urang', 'entong', 'tong', 'ulah', 'atuh', 'teh', 'mah', 'geus', 'rek', 'arek',
      'eureun', 'tulungan', 'ke', 'heula', 'kela', 'naon', 'aya', 'euy', 'da', 'cicing',
    ],
    clusters: ['eu', 'ny', 'keun', 'ng'],
  },
  id: {
    baku: [
      'saya', 'anda', 'tidak', 'bukan', 'bagaimana', 'tolong', 'berhenti', 'hentikan', 'awas',
      'bahaya', 'darurat', 'aman', 'lanjut', 'lanjutkan', 'tahan', 'tunggu', 'periksa', 'cek',
      'status', 'kendali', 'robot', 'tangan', 'wajah', 'pelan', 'cepat', 'baik', 'sekarang',
    ],
    betawi: ['gue', 'gua', 'elu', 'lu', 'lo', 'banget', 'dong', 'nih', 'sih', 'kagak', 'gak', 'nggak', 'gimana', 'bentar'],
    medan: ['kau', 'awak', 'kali', 'bah', 'cemana', 'macam', 'pulak', 'udah', 'janganlah'],
    timur: ['sa', 'ko', 'tong', 'tra', 'su', 'pace', 'mace', 'pi', 'kitong', 'dorang'],
    makassar: ['ta', 'ji', 'ki', 'mi', 'tawwa', 'kodong', 'beda', 'mentong', 'di'],
  },
  en: {
    standard: [
      'stop', 'halt', 'emergency', 'help', 'danger', 'hazard', 'warning', 'caution', 'hold',
      'wait', 'slow', 'safe', 'resume', 'proceed', 'reset', 'override', 'check', 'status',
      'please', 'robot', 'hand', 'face', 'yes', 'no', 'okay', 'alert', 'abort', 'clear',
    ],
    ngrams: ['th', 'sh', 'ch', 'wh', 'tion', 'ing', 'ous', 'qu', 'ght'],
  },
};

const INTENT_RULES = [
  {
    intent: 'EMERGENCY_STOP',
    distress: 0.96,
    canonicalId: 'HENTIKAN SEKARANG (DARURAT)',
    canonicalEn: 'EMERGENCY STOP NOW',
    tokens: [
      'stop', 'halt', 'abort', 'emergency', 'shutdown', 'freeze',
      'berhenti', 'hentikan', 'darurat', 'awas', 'bahaya', 'matiin', 'matikan',
      'mandheg', 'mandeg', 'ojo', 'kendel', 'eureun', 'liren', 'entong', 'ulah', 'tra boleh',
    ],
  },
  {
    intent: 'DISTRESS_HELP',
    distress: 0.90,
    canonicalId: 'BUTUH PERTOLONGAN / BAHAYA',
    canonicalEn: 'DISTRESS HELP / HAZARD',
    tokens: [
      'help', 'danger', 'mayday', 'injured', 'hurt', 'alarm', 'fire', 'leak',
      'tolong', 'tolongin', 'celaka', 'gawat', 'kebakaran', 'bocor', 'sakit',
      'tulung', 'nulung', 'pitulung', 'tulungan',
    ],
  },
  {
    intent: 'CAUTION_SLOW',
    distress: 0.56,
    canonicalId: 'PERLAMBAT / HATI-HATI',
    canonicalEn: 'SLOW DOWN / CAUTION',
    tokens: [
      'caution', 'careful', 'slow', 'wait', 'hold', 'pause',
      'hati', 'pelan', 'tunggu', 'tahan', 'bentar', 'sebentar',
      'alon', 'mengko', 'sek', 'sik', 'heula', 'kela', 'pelan-pelan',
    ],
  },
  {
    intent: 'SAFE_RESUME',
    distress: 0.08,
    canonicalId: 'AMAN / LANJUTKAN',
    canonicalEn: 'SAFE / RESUME OPERATION',
    tokens: [
      'safe', 'resume', 'proceed', 'clear', 'ok', 'okay', 'good', 'ready',
      'aman', 'lanjut', 'lanjutkan', 'baik', 'beres', 'siap',
      'nggih', 'inggih', 'monggo', 'wis', 'sampun', 'muhun', 'mangga', 'damang',
    ],
  },
  {
    intent: 'STATUS_QUERY',
    distress: 0.14,
    canonicalId: 'PERIKSA STATUS',
    canonicalEn: 'CHECK SYSTEM STATUS',
    tokens: [
      'check', 'status', 'inspect', 'report', 'sensor', 'what', 'how',
      'cek', 'periksa', 'laporan', 'bagaimana', 'gimana', 'kondisi',
      'piye', 'pripun', 'kumaha', 'cemana', 'naon',
    ],
  },
];

// Evaluasi kualitas sinyal audio mentah/statistik (SNR, clipping, RMS, ZCR)
export function evaluateAudioSignalQc(acoustic = {}) {
  const rms = clamp(Number(acoustic.rms ?? 0.08), 0, 1);
  const peak = clamp(Number(acoustic.peak ?? rms * 1.8), 0, 1);
  const noiseFloor = clamp(Number(acoustic.noiseFloor ?? 0.012), 1e-4, 0.5);
  const clipRatio = clamp(Number(acoustic.clipRatio ?? (peak >= 0.98 ? 0.18 : 0.0)), 0, 1);
  const durationMs = Math.max(0, Number(acoustic.durationMs ?? 800));
  const zcr = clamp(Number(acoustic.zcr ?? 0.14), 0, 1);

  const snrDb =
    acoustic.snrDb !== undefined && acoustic.snrDb !== null && Number.isFinite(Number(acoustic.snrDb))
      ? Number(acoustic.snrDb)
      : roundDp(20 * Math.log10(Math.max(1e-4, rms) / Math.max(1e-4, noiseFloor)), 2);

  let signalQc = 'PASS';
  if (rms < 0.005 || durationMs < 120) signalQc = 'REJECT_SILENT';
  else if (clipRatio > 0.14) signalQc = 'REJECT_CLIPPING';
  else if (snrDb < 6.0) signalQc = 'REJECT_LOW_SNR';

  return {
    signalQc,
    passed: signalQc === 'PASS',
    rms: roundDp(rms, 4),
    peak: roundDp(peak, 4),
    snrDb: roundDp(snrDb, 2),
    zcr: roundDp(zcr, 4),
    clipRatio: roundDp(clipRatio, 4),
    durationMs: Math.round(durationMs),
  };
}

function tokenizeSpeechText(text = '') {
  return String(text || '')
    .toLowerCase()
    .replace(/[^\p{L}\p{N}\s'-]/gu, ' ')
    .split(/\s+/)
    .filter(Boolean);
}

// QC Worker: Deteksi bahasa (EN/ID) + penyaringan Jawa, Sunda, & dialek regional Indonesia + normalisasi intent
export function screenVoiceWithQcWorker({
  transcript = '',
  acoustic = {},
  hintLocale = '',
  strictEnIdOnly = false,
} = {}) {
  const rawText = String(transcript || '').trim();
  const words = tokenizeSpeechText(rawText);
  const joined = ` ${words.join(' ')} `;
  const signal = evaluateAudioSignalQc({
    ...acoustic,
    durationMs: acoustic.durationMs ?? (words.length > 0 ? Math.max(450, words.length * 260) : acoustic.durationMs ?? 0),
    rms: acoustic.rms ?? (words.length > 0 ? 0.09 : 0.001),
  });

  // Hitung skor bahasa & dialek berbasis leksikal + kluster fonotaktik
  const scores = { en: 0.25, id: 0.25, jv: 0.12, su: 0.10 };
  const matchedMarkers = { en: [], id: [], jv: [], su: [], regionalId: [] };

  const countHits = (lex, weight, outArr, key) => {
    for (const token of words) {
      if (lex.includes(token)) {
        scores[key] += weight;
        outArr.push(token);
      }
    }
  };

  countHits(DIALECT_PROFILES.en.standard, 1.45, matchedMarkers.en, 'en');
  for (const ng of DIALECT_PROFILES.en.ngrams) {
    if (joined.includes(ng)) scores.en += 0.35;
  }

  countHits(DIALECT_PROFILES.id.baku, 1.35, matchedMarkers.id, 'id');
  countHits(DIALECT_PROFILES.id.betawi, 1.45, matchedMarkers.regionalId, 'id');
  countHits(DIALECT_PROFILES.id.medan, 1.45, matchedMarkers.regionalId, 'id');
  countHits(DIALECT_PROFILES.id.timur, 1.45, matchedMarkers.regionalId, 'id');
  countHits(DIALECT_PROFILES.id.makassar, 1.40, matchedMarkers.regionalId, 'id');

  countHits(DIALECT_PROFILES.jv.ngoko, 1.75, matchedMarkers.jv, 'jv');
  countHits(DIALECT_PROFILES.jv.krama, 1.95, matchedMarkers.jv, 'jv');
  for (const cl of DIALECT_PROFILES.jv.clusters) {
    if (joined.includes(cl)) scores.jv += 0.42;
  }

  countHits(DIALECT_PROFILES.su.lemes, 1.85, matchedMarkers.su, 'su');
  countHits(DIALECT_PROFILES.su.loma, 1.75, matchedMarkers.su, 'su');
  for (const cl of DIALECT_PROFILES.su.clusters) {
    if (joined.includes(cl)) scores.su += 0.44;
  }

  const hl = String(hintLocale || '').toLowerCase();
  if (words.length === 0) {
    if (hl.startsWith('en')) scores.en += 1.0;
    else if (hl.startsWith('jv')) scores.jv += 1.0;
    else if (hl.startsWith('su')) scores.su += 1.0;
    else scores.id += 0.9;
  } else {
    if (hl.startsWith('en')) scores.en += 0.15;
    if (hl.startsWith('id')) scores.id += 0.15;
  }

  // Softmax posterior lintas EN / ID / JV / SU
  const keys = ['en', 'id', 'jv', 'su'];
  const maxS = Math.max(...keys.map((k) => scores[k]));
  const exps = keys.map((k) => Math.exp(clamp(scores[k] - maxS, -12, 12)));
  const expSum = exps.reduce((a, b) => a + b, 0) || 1;
  const probs = {};
  keys.forEach((k, i) => {
    probs[k] = roundDp(exps[i] / expSum, 4);
  });

  // Bahasa utama & identifikasi sub-dialek
  let detectedLanguage = 'id';
  let topScore = -1;
  for (const k of keys) {
    if (probs[k] > topScore) {
      topScore = probs[k];
      detectedLanguage = k;
    }
  }

  let detectedDialect = 'indonesia-baku';
  let isRegionalDialect = false;
  let dialectCategory = 'canonical_id';

  if (detectedLanguage === 'en') {
    detectedDialect = 'english-standard';
    dialectCategory = 'canonical_en';
  } else if (detectedLanguage === 'jv') {
    const kramaHits = words.filter((w) => DIALECT_PROFILES.jv.krama.includes(w)).length;
    detectedDialect = kramaHits > 0 ? 'jawa-krama' : 'jawa-ngoko';
    isRegionalDialect = true;
    dialectCategory = 'screened_jawa';
  } else if (detectedLanguage === 'su') {
    const lemesHits = words.filter((w) => DIALECT_PROFILES.su.lemes.includes(w)).length;
    detectedDialect = lemesHits > 0 ? 'sunda-lemes' : 'sunda-loma';
    isRegionalDialect = true;
    dialectCategory = 'screened_sunda';
  } else {
    const betawiH = words.filter((w) => DIALECT_PROFILES.id.betawi.includes(w)).length;
    const medanH = words.filter((w) => DIALECT_PROFILES.id.medan.includes(w)).length;
    const timurH = words.filter((w) => DIALECT_PROFILES.id.timur.includes(w)).length;
    const makassarH = words.filter((w) => DIALECT_PROFILES.id.makassar.includes(w)).length;
    if (betawiH > 0) {
      detectedDialect = 'indonesia-betawi';
      isRegionalDialect = true;
      dialectCategory = 'screened_id_dialect';
    } else if (medanH > 0) {
      detectedDialect = 'indonesia-medan';
      isRegionalDialect = true;
      dialectCategory = 'screened_id_dialect';
    } else if (timurH > 0) {
      detectedDialect = 'indonesia-timur';
      isRegionalDialect = true;
      dialectCategory = 'screened_id_dialect';
    } else if (makassarH > 0) {
      detectedDialect = 'indonesia-makassar';
      isRegionalDialect = true;
      dialectCategory = 'screened_id_dialect';
    }
  }

  // Klasifikasi intent terstandar EN/ID (lintas dialek Jawa/Sunda/Indonesia)
  let matchedIntent = {
    intent: words.length > 0 ? 'CONVERSATIONAL' : 'SILENT_FRAME',
    distress: words.length > 0 ? 0.16 : 0.0,
    canonicalId: words.length > 0 ? rawText : 'TIDAK ADA SUARA',
    canonicalEn: words.length > 0 ? rawText : 'NO SPEECH DETECTED',
  };

  for (const rule of INTENT_RULES) {
    if (words.some((w) => rule.tokens.includes(w))) {
      matchedIntent = rule;
      break;
    }
  }

  // Kenaikan skor stres vokal bila ZCR & RMS tinggi (teriakan/panik)
  const vocalStressBoost = signal.rms > 0.28 && signal.zcr > 0.22 ? 0.18 : 0.0;
  const distressScore = roundDp(clamp(matchedIntent.distress + vocalStressBoost, 0, 1), 4);
  const isSafetyCritical =
    matchedIntent.intent === 'EMERGENCY_STOP' || matchedIntent.intent === 'DISTRESS_HELP';

  let qcStatus = 'ACCEPTED_CANONICAL';
  let qcAction = 'PASS_DIRECT';
  let allowedForPipeline = signal.passed;

  if (!signal.passed) {
    qcStatus = signal.signalQc;
    qcAction = 'REJECT_AUDIO_QUALITY';
    allowedForPipeline = false;
  } else if (isRegionalDialect) {
    if (strictEnIdOnly && !isSafetyCritical) {
      qcStatus = `QUARANTINED_${detectedDialect.toUpperCase().replace(/-/g, '_')}`;
      qcAction = 'FILTERED_DIALECT_QUARANTINED';
      allowedForPipeline = false;
    } else {
      qcStatus = `SCREENED_${detectedDialect.toUpperCase().replace(/-/g, '_')}`;
      qcAction = 'DIALECT_NORMALIZED_TO_EN_ID';
      allowedForPipeline = true;
    }
  }

  return {
    qcWorkerEngine: 'qc-voice-dialect-filter-v1',
    transcript: rawText,
    wordCount: words.length,
    signal,
    detectedLanguage,
    canonicalLocale: detectedLanguage === 'en' ? 'en' : 'id',
    detectedDialect,
    dialectCategory,
    isRegionalDialect,
    languagePosteriors: probs,
    dialectConfidence: roundDp(topScore, 4),
    matchedMarkers,
    normalizedIntent: matchedIntent.intent,
    canonicalCommandId: matchedIntent.canonicalId,
    canonicalCommandEn: matchedIntent.canonicalEn,
    distressScore,
    isSafetyCritical,
    qcStatus,
    qcAction,
    allowedForPipeline,
  };
}
