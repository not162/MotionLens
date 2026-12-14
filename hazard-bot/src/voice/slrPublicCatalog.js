// Katalog Dataset Publik OpenSLR (SLR 36, SLR 34, Bahasa Indonesia, & Noise SLR 17) + Rekaman Kustom Pengguna untuk HazardBot

import crypto from 'node:crypto';

export const OPENSLR_CATALOG = {
  SLR36: {
    id: 'SLR36',
    name: 'OpenSLR 36 — Large Sundanese ASR Training Data Set',
    url: 'https://www.openslr.org/36/',
    license: 'CC BY-SA 4.0',
    category: 'speech',
    region: 'Indonesia (Jawa Barat / Sunda)',
    manifestFormat: 'utt_spk_text.tsv',
    sampleRateHz: 16000,
    utterancesApprox: 220000,
    dubbingRole: 'Korpus ASR daerah Indonesia & sulih suara adaptif lintas dialek.',
  },
  SLR34: {
    id: 'SLR34',
    name: 'OpenSLR 34 — Santiago Spanish Lexicon (Alignment Fonetik & Slot Kustom SLR34)',
    url: 'https://www.openslr.org/34/',
    license: 'Public OpenSLR Resource',
    category: 'lexicon_alignment',
    region: 'Global Lexicon + Jembatan Fonetik Indonesia (bersama SLR36/SLR44/SLR35)',
    manifestFormat: 'lexicon.tsv / custom_utt_spk_text.tsv',
    sampleRateHz: 16000,
    entriesApprox: 112000,
    dubbingRole: 'Kamus pelafalan & grafem-ke-fonem (G2P) untuk sinkronisasi sulih suara serta slot manifest SLR 34 kustom pengguna.',
  },
  ID_PUBLIC: {
    id: 'ID_PUBLIC',
    name: 'Korpus Publik Suara Bahasa Indonesia (Baku & Dialek Nusantara)',
    url: 'https://www.openslr.org/resources.php',
    license: 'CC0 / CC BY-SA 4.0',
    category: 'speech_indonesia',
    region: 'Indonesia (Nasional)',
    manifestFormat: 'jsonl / tsv',
    sampleRateHz: 16000,
    utterancesApprox: 48000,
    dubbingRole: 'Naskah sulih suara Bahasa Indonesia & perintah keselamatan industri real-time.',
  },
  SLR17_NOISE: {
    id: 'SLR17_NOISE',
    name: 'OpenSLR 17 — MUSAN Noise SLR (Profil Bising Industri, Ruangan & Percakapan)',
    url: 'https://www.openslr.org/17/',
    license: 'CC BY 4.0',
    category: 'noise_slr',
    region: 'Universal Acoustic Noise Floor Reference',
    manifestFormat: 'noise-profile-fft',
    sampleRateHz: 16000,
    dubbingRole: 'Referensi spektrum derau (noise floor) untuk pengurangan derau Wiener & kalibrasi SPL keselamatan.',
  },
};

export const PUBLIC_SEED_PROMPTS = [
  {
    id: 'slr36-id-001',
    dataset: 'SLR36',
    language: 'su',
    targetLocale: 'id',
    speaker: 'spk_slr36_01',
    text: 'punten mangga pariksa kaayaan mesin ayeuna pisan',
    indonesiaEquivalent: 'permisi silakan periksa kondisi mesin sekarang juga',
    topic: 'dubbing_inspeksi',
    origin: 'PUBLIC_SLR36',
  },
  {
    id: 'slr36-id-002',
    dataset: 'SLR36',
    language: 'su',
    targetLocale: 'id',
    speaker: 'spk_slr36_02',
    text: 'eureun ulah maju aya halangan di hareup',
    indonesiaEquivalent: 'berhenti jangan maju ada halangan di depan',
    topic: 'keselamatan_sulih_suara',
    origin: 'PUBLIC_SLR36',
  },
  {
    id: 'slr34-lex-001',
    dataset: 'SLR34',
    language: 'id',
    targetLocale: 'id',
    speaker: 'lex_slr34_g2p_01',
    text: 'kalibrasi fonem suara jernih tanpa gema untuk sulih suara',
    indonesiaEquivalent: 'kalibrasi fonem suara jernih tanpa gema untuk sulih suara',
    lexiconRef: 'SLR34 G2P prosody slot -> ID-IPA',
    topic: 'pelafalan_jernih',
    origin: 'PUBLIC_SLR34',
  },
  {
    id: 'slr34-lex-002',
    dataset: 'SLR34',
    language: 'es-id-align',
    targetLocale: 'id',
    speaker: 'lex_slr34_bridge_02',
    text: 'parada de emergencia | hentikan darurat zona berbahaya',
    indonesiaEquivalent: 'hentikan darurat zona berbahaya',
    lexiconRef: 'SLR34 phonetic alignment -> ID safety',
    topic: 'lexicon_keselamatan',
    origin: 'PUBLIC_SLR34',
  },
  {
    id: 'id-pub-001',
    dataset: 'ID_PUBLIC',
    language: 'id',
    targetLocale: 'id',
    speaker: 'spk_id_studio_01',
    text: 'hentikan operasi segera apabila jarak tangan mendekati zona berbahaya',
    indonesiaEquivalent: 'hentikan operasi segera apabila jarak tangan mendekati zona berbahaya',
    topic: 'keselamatan_industri',
    origin: 'PUBLIC_ID',
  },
  {
    id: 'slr17-noise-001',
    dataset: 'SLR17_NOISE',
    language: 'noise_ref',
    targetLocale: 'id',
    speaker: 'musan_industrial_fan',
    text: 'profil derau kipas industri dan gema ruangan 42 dB SPL untuk kalibrasi wiener',
    indonesiaEquivalent: 'profil derau kipas industri 42 dB SPL',
    topic: 'noise_slr',
    origin: 'PUBLIC_SLR17',
  },
];

const CUSTOM_USER_RECORDS = [];

export function registerCustomVoiceRecord(record = {}) {
  const transcript = String(record.transcript || record.text || '').trim();
  const targetDataset = ['SLR36', 'SLR34', 'ID_PUBLIC', 'CUSTOM_USER'].includes(String(record.dataset || '').toUpperCase())
    ? String(record.dataset).toUpperCase()
    : 'SLR36';
  const digest = crypto
    .createHash('sha256')
    .update(`${transcript}|${record.speaker || 'operator'}|${Date.now()}`)
    .digest('hex')
    .slice(0, 16);

  const entry = {
    id: record.id || `hb-usr-${targetDataset.toLowerCase()}-${digest.slice(0, 8)}`,
    dataset: targetDataset,
    language: String(record.language || (targetDataset === 'SLR36' ? 'su' : 'id')),
    targetLocale: 'id',
    speaker: String(record.speaker || 'operator_mic'),
    text: transcript || 'rekaman sulih suara operator bahasa indonesia',
    indonesiaEquivalent: String(record.indonesiaEquivalent || transcript || 'rekaman sulih suara operator bahasa indonesia'),
    origin: record.isSynthetic ? 'SINTETIS' : 'HUMAN_RECORD',
    isSynthetic: Boolean(record.isSynthetic),
    sampleRateHz: Number(record.sampleRateHz || 16000),
    durationMs: Math.max(120, Number(record.durationMs || 1200)),
    metrics: record.metrics || null,
    manifestSha256: digest,
    createdAt: new Date().toISOString(),
  };
  CUSTOM_USER_RECORDS.push(entry);
  if (CUSTOM_USER_RECORDS.length > 256) CUSTOM_USER_RECORDS.shift();
  return entry;
}

export function getCustomVoiceRecords() {
  return [...CUSTOM_USER_RECORDS];
}

export function searchPublicAndCustomVoiceDatasets({ query = '', dataset = 'ALL', includeCustom = true } = {}) {
  const q = String(query || '').trim().toLowerCase();
  const ds = String(dataset || 'ALL').trim().toUpperCase();
  const pool = [...PUBLIC_SEED_PROMPTS, ...(includeCustom ? CUSTOM_USER_RECORDS : [])];

  const filtered = pool.filter((item) => {
    if (ds !== 'ALL' && ds !== '' && String(item.dataset || '').toUpperCase() !== ds) return false;
    if (!q) return true;
    const hay = `${item.id} ${item.dataset} ${item.language} ${item.text} ${item.indonesiaEquivalent || ''} ${item.topic || ''}`.toLowerCase();
    return q.split(/\s+/).every((tok) => hay.includes(tok));
  });

  return {
    query: query || '',
    datasetFilter: ds || 'ALL',
    catalogs: Object.values(OPENSLR_CATALOG).filter((c) => ds === 'ALL' || ds === '' || c.id === ds),
    totalMatches: filtered.length,
    customRecordCount: CUSTOM_USER_RECORDS.length,
    slr36PreparedCount: pool.filter((i) => i.dataset === 'SLR36').length,
    slr34PreparedCount: pool.filter((i) => i.dataset === 'SLR34').length,
    indonesiaPreparedCount: pool.filter((i) => i.dataset === 'ID_PUBLIC' || i.targetLocale === 'id').length,
    items: filtered.slice(0, 60),
  };
}
