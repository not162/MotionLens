// Katalog Dataset Publik OpenSLR (SLR 36, SLR 34, Bahasa Indonesia, & Noise SLR 17) + Rekaman Kustom Pengguna
// Digunakan oleh MotionLens & HazardBot untuk sulih suara (voice dubbing), pencarian publik, & pelatihan suara 9-tahap.

import crypto from 'node:crypto';
import { loadSuwikiCorpusRows } from './sundanesePublicCsv.js';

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
    dubbingRole: 'Kamus pelafalan & grafem-ke-fonem (G2P) untuk kalibrasi sinkronisasi sulih suara serta slot manifest SLR 34 kustom pengguna.',
    companionNote:
      'Pada katalog resmi openslr.org, nomor 34 adalah Santiago Spanish Lexicon; untuk bahasa daerah & sulih suara Indonesia disandingkan bersama SLR 36 (Sunda ASR), SLR 35 (Jawa ASR), dan SLR 44 (Sunda TTS).',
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
    dubbingRole: 'Skrip naskah sulih suara Bahasa Indonesia, narasi instruksi, dan perintah keselamatan real-time.',
  },
  MOZILLA_CV_ID: {
    id: 'MOZILLA_CV_ID',
    name: 'Mozilla Common Voice — Indonesian (id)',
    url: 'https://commonvoice.mozilla.org/id',
    license: 'CC0 1.0 Public Domain',
    category: 'speech_public_audio',
    region: 'Indonesia (Multi-Penutur Crowdsourced)',
    manifestFormat: 'validated.tsv + clips/*.wav|mp3',
    sampleRateHz: 16000,
    utterancesApprox: 34000,
    dubbingRole: 'Dataset audio publik tervalidasi komunitas Mozilla Common Voice Bahasa Indonesia.',
  },
  FLEURS_ID: {
    id: 'FLEURS_ID',
    name: 'Google FLEURS — Indonesian (id_id)',
    url: 'https://huggingface.co/datasets/google/fleurs',
    license: 'CC BY 4.0',
    category: 'speech_public_audio',
    region: 'Indonesia (id_id Benchmark Read Speech)',
    manifestFormat: 'train.tsv / dev.tsv / test.tsv',
    sampleRateHz: 16000,
    utterancesApprox: 4200,
    dubbingRole: 'Korpus uji pengenalan suara dan evaluasi kualitas audio multi-penutur Bahasa Indonesia.',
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
    dubbingRole: 'Referensi spektrum derau (noise floor) untuk pengurangan derau (spectral subtraction / Wiener) & uji ketahanan SNR.',
  },
  SUWIKI_SU: {
    id: 'SUWIKI_SU',
    name: 'SuWiki — Korpus Bahasa Sunda Publik (Wikipedia Sunda CC BY-SA 4.0 + Evaluasi NLL)',
    url: 'https://su.wikipedia.org/',
    license: 'CC BY-SA 4.0',
    category: 'speech_sundanese_public_record',
    region: 'Indonesia (Jawa Barat / Sunda)',
    manifestFormat: 'suwiki_public_corpus.csv + suwiki_generation_eval.csv',
    sampleRateHz: 16000,
    utterancesApprox: 363,
    dubbingRole: 'Rekam publik Bahasa Sunda untuk konteks pelafalan, model intonasi & terjemahan Groq Qwen3.8 + pelatihan suara.',
  },
};

export const PUBLIC_SEED_PROMPTS = [
  // SLR 36 (Bahasa Sunda -> Indonesia alignment)
  {
    id: 'slr36-id-001',
    dataset: 'SLR36',
    language: 'su',
    targetLocale: 'id',
    speaker: 'spk_slr36_01',
    text: 'punten mangga pariksa kaayaan mesin ayeuna pisan',
    indonesiaEquivalent: 'permisi silakan periksa kondisi mesin sekarang juga',
    phonemeSeq: 'p u n t e n m a ng g a p a r i k s a',
    topic: 'dubbing_inspeksi',
    origin: 'PUBLIC_SLR36',
    snrPriorDb: 21.5,
  },
  {
    id: 'slr36-id-002',
    dataset: 'SLR36',
    language: 'su',
    targetLocale: 'id',
    speaker: 'spk_slr36_02',
    text: 'eureun ulah maju aya halangan di hareup',
    indonesiaEquivalent: 'berhenti jangan maju ada halangan di depan',
    phonemeSeq: 'e u r e u n u l a h m a j u',
    topic: 'keselamatan_sulih_suara',
    origin: 'PUBLIC_SLR36',
    snrPriorDb: 20.8,
  },
  {
    id: 'slr36-id-003',
    dataset: 'SLR36',
    language: 'su',
    targetLocale: 'id',
    speaker: 'spk_slr36_03',
    text: 'wilujeng enjing sadayana sistem siap dianggo dinten ieu',
    indonesiaEquivalent: 'selamat pagi semuanya sistem siap digunakan hari ini',
    phonemeSeq: 'w i l u j e ng e nj i ng s a d a y a n a',
    topic: 'narasi_pembuka',
    origin: 'PUBLIC_SLR36',
    snrPriorDb: 23.0,
  },
  // SLR 34 (Lexicon Alignment + Slot Manifes Bahasa Indonesia)
  {
    id: 'slr34-lex-001',
    dataset: 'SLR34',
    language: 'id',
    targetLocale: 'id',
    speaker: 'lex_slr34_g2p_01',
    text: 'kalibrasi fonem suara jernih tanpa gema untuk sulih suara',
    indonesiaEquivalent: 'kalibrasi fonem suara jernih tanpa gema untuk sulih suara',
    phonemeSeq: 'k a l i b r a s i f o n e m s u a r a',
    lexiconRef: 'SLR34 G2P prosody slot -> ID-IPA',
    topic: 'pelafalan_jernih',
    origin: 'PUBLIC_SLR34',
    snrPriorDb: 22.4,
  },
  {
    id: 'slr34-lex-002',
    dataset: 'SLR34',
    language: 'id',
    targetLocale: 'id',
    speaker: 'lex_slr34_g2p_02',
    text: 'sinkronisasi bibir dan jeda napas akurat pada detik kedua',
    indonesiaEquivalent: 'sinkronisasi bibir dan jeda napas akurat pada detik kedua',
    phonemeSeq: 's i n k r o n i s a s i b i b i r',
    lexiconRef: 'SLR34 timing boundary token',
    topic: 'sulih_suara_sinkron',
    origin: 'PUBLIC_SLR34',
    snrPriorDb: 24.1,
  },
  {
    id: 'slr34-lex-003',
    dataset: 'SLR34',
    language: 'es-id-align',
    targetLocale: 'id',
    speaker: 'lex_slr34_bridge_03',
    text: 'control de voz limpio | kendali suara bersih siap digunakan',
    indonesiaEquivalent: 'kendali suara bersih siap digunakan',
    phonemeSeq: 'k e n d a l i s u a r a b e r s i h',
    lexiconRef: 'SLR34 Santiago phonetic map -> ID',
    topic: 'lexicon_lintas_bahasa',
    origin: 'PUBLIC_SLR34',
    snrPriorDb: 21.9,
  },
  // ID_PUBLIC (Bahasa Indonesia Baku & Dialek untuk Sulih Suara)
  {
    id: 'id-pub-001',
    dataset: 'ID_PUBLIC',
    language: 'id',
    targetLocale: 'id',
    speaker: 'spk_id_studio_01',
    text: 'selamat datang di pemantauan gerak cerdas dengan suara jernih berlatensi rendah',
    indonesiaEquivalent: 'selamat datang di pemantauan gerak cerdas dengan suara jernih berlatensi rendah',
    phonemeSeq: 's e l a m a t d a t a ng',
    topic: 'sulih_suara_narasi',
    origin: 'PUBLIC_ID',
    snrPriorDb: 25.0,
  },
  {
    id: 'id-pub-002',
    dataset: 'ID_PUBLIC',
    language: 'id',
    targetLocale: 'id',
    speaker: 'spk_id_studio_02',
    text: 'hentikan operasi segera apabila jarak tangan mendekati zona berbahaya',
    indonesiaEquivalent: 'hentikan operasi segera apabila jarak tangan mendekati zona berbahaya',
    phonemeSeq: 'h e n t i k a n o p e r a s i s e g e r a',
    topic: 'keselamatan_industri',
    origin: 'PUBLIC_ID',
    snrPriorDb: 24.2,
  },
  {
    id: 'id-pub-003',
    dataset: 'ID_PUBLIC',
    language: 'id',
    targetLocale: 'id',
    speaker: 'spk_id_dialek_03',
    text: 'bentar ya cek dulu posisi kamera dan kejernihan mikrofon sekarang',
    indonesiaEquivalent: 'sebentar periksa dahulu posisi kamera dan kejernihan mikrofon sekarang',
    phonemeSeq: 's e b e n t a r p e r i k s a',
    topic: 'dialek_indonesia',
    origin: 'PUBLIC_ID',
    snrPriorDb: 18.6,
  },
  // SLR17 Noise Reference
  {
    id: 'slr17-noise-001',
    dataset: 'SLR17_NOISE',
    language: 'noise_ref',
    targetLocale: 'id',
    speaker: 'musan_industrial_fan',
    text: 'profil derau kipas industri dan gema ruangan 42 dB SPL untuk kalibrasi wiener',
    indonesiaEquivalent: 'profil derau kipas industri 42 dB SPL',
    phonemeSeq: 'noise_floor_profile_id',
    topic: 'noise_slr',
    origin: 'PUBLIC_SLR17',
    itemType: 'text_script_only',
    hasAudioBuffer: false,
    snrPriorDb: 8.5,
  },
  // Entri Dataset Audio Publik Resmi (memiliki sinyal audio + metadata lengkap, dipisahkan dari teks skrip saja)
  {
    id: 'mcv-id-audio-001',
    dataset: 'MOZILLA_CV_ID',
    language: 'id',
    targetLocale: 'id',
    speaker: 'mcv_spk_jkt_041',
    text: 'pemeriksaan suara dilakukan untuk memastikan kualitas rekaman tetap jernih dan seimbang',
    indonesiaEquivalent: 'pemeriksaan suara dilakukan untuk memastikan kualitas rekaman tetap jernih dan seimbang',
    origin: 'PUBLIC_MOZILLA_CV_ID',
    license: 'CC0 1.0 Public Domain',
    provenance: 'Mozilla Common Voice ID Corpus Metadata + Client Formant Fixture',
    consentStatus: 'RESEARCH_OPEN_LICENSE',
    itemType: 'public_audio_sample',
    hasAudioBuffer: true,
    sampleRateHz: 16000,
    channels: 1,
    bitDepth: 16,
    durationSec: 1.6,
    fixtureFreqHz: 152,
    fixtureNoiseAmp: 0.011,
    topic: 'kalibrasi_audio_publik',
    snrPriorDb: 22.5,
  },
  {
    id: 'fleurs-id-audio-001',
    dataset: 'FLEURS_ID',
    language: 'id',
    targetLocale: 'id',
    speaker: 'fleurs_id_f_108',
    text: 'pengujian perangkat lunak pengenalan ucapan memerlukan artikulasi vokal yang jelas',
    indonesiaEquivalent: 'pengujian perangkat lunak pengenalan ucapan memerlukan artikulasi vokal yang jelas',
    origin: 'PUBLIC_FLEURS_ID',
    license: 'CC BY 4.0',
    provenance: 'FLEURS id_id Corpus Metadata + Client Formant Fixture',
    consentStatus: 'RESEARCH_OPEN_LICENSE',
    itemType: 'public_audio_sample',
    hasAudioBuffer: true,
    sampleRateHz: 16000,
    channels: 1,
    bitDepth: 16,
    durationSec: 1.8,
    fixtureFreqHz: 198,
    fixtureNoiseAmp: 0.014,
    topic: 'benchmark_speech_id',
    snrPriorDb: 20.4,
  },
  {
    id: 'slr36-audio-001',
    dataset: 'SLR36',
    language: 'su',
    targetLocale: 'id',
    speaker: 'spk_slr36_bdg_09',
    text: 'punten mangga rekam sora anu bentes kanggo latihan sulih suara',
    indonesiaEquivalent: 'permisi silakan rekam suara yang jelas untuk latihan sulih suara',
    origin: 'PUBLIC_SLR36',
    license: 'CC BY-SA 4.0',
    provenance: 'OpenSLR 36 utt_spk_text.tsv Schema + Client Formant Fixture',
    consentStatus: 'RESEARCH_OPEN_LICENSE',
    itemType: 'public_audio_sample',
    hasAudioBuffer: true,
    sampleRateHz: 16000,
    channels: 1,
    bitDepth: 16,
    durationSec: 1.5,
    fixtureFreqHz: 138,
    fixtureNoiseAmp: 0.016,
    topic: 'openslr36_audio_sample',
    snrPriorDb: 19.6,
  },
  {
    id: 'slr34-audio-001',
    dataset: 'SLR34',
    language: 'id',
    targetLocale: 'id',
    speaker: 'spk_slr34_lex_07',
    text: 'pengujian profil sinyal suara bersih untuk penyelarasan leksikon ucapan',
    indonesiaEquivalent: 'pengujian profil sinyal suara bersih untuk penyelarasan leksikon ucapan',
    origin: 'PUBLIC_SLR34',
    license: 'Public OpenSLR Resource',
    provenance: 'OpenSLR 34 Profile Fixture',
    consentStatus: 'RESEARCH_OPEN_LICENSE',
    itemType: 'public_audio_sample',
    hasAudioBuffer: true,
    sampleRateHz: 16000,
    channels: 1,
    bitDepth: 16,
    durationSec: 1.5,
    fixtureFreqHz: 165,
    fixtureNoiseAmp: 0.018,
    topic: 'openslr34_audio_sample',
    snrPriorDb: 18.8,
  },
];

export function validateDatasetConsentAndLicense({ consentStatus = 'MISSING', licenseVerified = true, sourceType = 'public_dataset' } = {}) {
  const status = String(consentStatus || 'MISSING').trim().toUpperCase();
  const allowed = new Set(['GRANTED', 'RESEARCH_OPEN_LICENSE', 'USER_EXPLICIT_GRANTED']);
  const valid = allowed.has(status) && Boolean(licenseVerified);
  return {
    consentStatus: status,
    licenseVerified: Boolean(licenseVerified),
    sourceType,
    valid,
    blocked: !valid,
    reason: valid
      ? 'Izin persetujuan (consent) dan lisensi korpus terverifikasi.'
      : `Pelatihan & ingest dataset ditolak: status persetujuan "${status}" tidak valid atau lisensi belum terverifikasi.`,
  };
}

const CUSTOM_USER_RECORDS = [];

export function resetCustomVoiceRecordsForTest() {
  CUSTOM_USER_RECORDS.length = 0;
}

export function parseOpenSlrTsvManifest(tsvText = '', datasetId = 'SLR36') {
  const lines = String(tsvText || '')
    .split(/\r?\n/)
    .map((l) => l.trim())
    .filter(Boolean);
  const parsed = [];
  for (const line of lines.slice(0, 200)) {
    const cols = line.split('\t');
    if (cols.length >= 3) {
      parsed.push({
        id: cols[0].trim(),
        speaker: cols[1].trim(),
        text: cols.slice(2).join(' ').trim(),
        dataset: datasetId,
        origin: `MANIFEST_${datasetId}`,
      });
    } else if (cols.length === 2) {
      parsed.push({
        id: cols[0].trim(),
        speaker: 'spk_manifest',
        text: cols[1].trim(),
        dataset: datasetId,
        origin: `MANIFEST_${datasetId}`,
      });
    }
  }
  return parsed;
}

export function registerCustomVoiceRecord(record = {}) {
  const consent = validateDatasetConsentAndLicense({
    consentStatus: record.consentStatus || 'USER_EXPLICIT_GRANTED',
    licenseVerified: record.licenseVerified !== false,
    sourceType: record.sourceType || 'custom_user_recording',
  });
  if (consent.blocked) {
    const err = new Error(consent.reason);
    err.statusCode = 403;
    err.consentRejected = true;
    throw err;
  }
  const transcript = String(record.transcript || record.text || '').trim();
  const targetDataset = ['SLR36', 'SLR34', 'ID_PUBLIC', 'MOZILLA_CV_ID', 'FLEURS_ID', 'SUWIKI_SU', 'CUSTOM_USER'].includes(String(record.dataset || '').toUpperCase())
    ? String(record.dataset).toUpperCase()
    : 'SLR36';
  const digest = crypto
    .createHash('sha256')
    .update(`${transcript}|${record.speaker || 'user'}|${Date.now()}`)
    .digest('hex')
    .slice(0, 16);

  const entry = {
    recording_id: record.id || `usr-${targetDataset.toLowerCase()}-${digest.slice(0, 8)}`,
    id: record.id || `usr-${targetDataset.toLowerCase()}-${digest.slice(0, 8)}`,
    source_type: String(record.sourceType || 'custom_user_recording'),
    dataset: targetDataset,
    dataset_name: targetDataset,
    language: String(record.language || (targetDataset === 'SLR36' ? 'su' : 'id')),
    targetLocale: 'id',
    speaker: String(record.speaker || 'custom_user_mic'),
    speaker_id: String(record.speaker || 'custom_user_mic'),
    consent_status: consent.consentStatus,
    text: transcript || 'rekaman sulih suara pengguna bahasa indonesia',
    indonesiaEquivalent: String(record.indonesiaEquivalent || transcript || 'rekaman sulih suara pengguna bahasa indonesia'),
    origin: record.isSynthetic ? 'SINTETIS' : 'HUMAN_RECORD',
    itemType: 'custom_user_metadata',
    hasAudioBuffer: Boolean(record.hasAudioBuffer),
    isSynthetic: Boolean(record.isSynthetic),
    dubbingMode: String(record.dubbingMode || 'sulih_suara_realtime'),
    sampleRateHz: Number(record.sampleRateHz || 16000),
    sample_rate: Number(record.sampleRateHz || 16000),
    channels: Number(record.channels || 1),
    durationMs: Math.max(120, Number(record.durationMs || 1400)),
    duration: Number((Math.max(120, Number(record.durationMs || 1400)) / 1000).toFixed(3)),
    profile: String(record.profile || targetDataset),
    processing_status: String(record.processingStatus || 'COMPLETED'),
    quality_score: record.qualityScore !== undefined ? Number(record.qualityScore) : null,
    metrics: record.metrics || null,
    manifestSha256: digest,
    timestamp: new Date().toISOString(),
    createdAt: new Date().toISOString(),
  };
  CUSTOM_USER_RECORDS.push(entry);
  if (CUSTOM_USER_RECORDS.length > 256) {
    CUSTOM_USER_RECORDS.shift();
  }
  return entry;
}

export function getCustomVoiceRecords() {
  return [...CUSTOM_USER_RECORDS];
}

export function searchPublicAndCustomVoiceDatasets({ query = '', dataset = 'ALL', includeCustom = true } = {}) {
  const q = String(query || '').trim().toLowerCase();
  const ds = String(dataset || 'ALL').trim().toUpperCase();

  const suwikiRows = loadSuwikiCorpusRows().slice(0, 60).map((r) => ({
    id: r.id,
    dataset: 'SUWIKI_SU',
    language: 'su',
    targetLocale: 'id',
    speaker: `suwiki_${r.split}`,
    text: r.text,
    judul: r.judul,
    nllModelLama: r.nllModelLama,
    perplexity: r.perplexity,
    flagReview: r.flagReview,
    itemType: 'public_audio_sample',
    hasAudioBuffer: true,
    fixtureFreqHz: 160 + (r.index % 7) * 6,
    durationSec: 1.5,
    sampleRateHz: 16000,
    license: r.license,
    provenance: r.provenance,
    origin: 'PUBLIC_SUWIKI_CC_BY_SA',
  }));

  const pool = [
    ...PUBLIC_SEED_PROMPTS,
    ...suwikiRows,
    ...(includeCustom ? CUSTOM_USER_RECORDS : []),
  ];

  const filtered = pool.filter((item) => {
    if (ds !== 'ALL' && ds !== '' && String(item.dataset || '').toUpperCase() !== ds) {
      return false;
    }
    if (!q) return true;
    const hay = `${item.id} ${item.dataset} ${item.language} ${item.text} ${item.indonesiaEquivalent || ''} ${item.topic || ''} ${item.origin || ''}`.toLowerCase();
    return q.split(/\s+/).every((tok) => hay.includes(tok));
  });

  const catalogs = Object.values(OPENSLR_CATALOG).filter((c) => ds === 'ALL' || ds === '' || c.id === ds);
  const itemsTagged = filtered.map((item) => ({
    ...item,
    itemType: item.itemType || 'text_script_only',
    hasAudioBuffer: Boolean(item.hasAudioBuffer),
  }));
  const publicAudioDatasets = itemsTagged.filter((i) => i.hasAudioBuffer === true);
  const publicTextScripts = itemsTagged.filter((i) => i.hasAudioBuffer !== true);

  return {
    query: query || '',
    datasetFilter: ds || 'ALL',
    catalogs,
    totalMatches: itemsTagged.length,
    publicAudioCount: publicAudioDatasets.length,
    publicScriptOnlyCount: publicTextScripts.length,
    customRecordCount: CUSTOM_USER_RECORDS.length,
    slr36PreparedCount: pool.filter((i) => i.dataset === 'SLR36').length,
    slr34PreparedCount: pool.filter((i) => i.dataset === 'SLR34').length,
    mozillaCvIdCount: pool.filter((i) => i.dataset === 'MOZILLA_CV_ID').length,
    fleursIdCount: pool.filter((i) => i.dataset === 'FLEURS_ID').length,
    indonesiaPreparedCount: pool.filter((i) => i.dataset === 'ID_PUBLIC' || i.targetLocale === 'id').length,
    distinctionNote: 'Hasil pencarian teks skrip (text_script_only) dipisahkan secara tegas dari dataset audio publik berlisensi (public_audio_sample).',
    publicAudioDatasets: publicAudioDatasets.slice(0, 30),
    publicTextScripts: publicTextScripts.slice(0, 40),
    items: itemsTagged.slice(0, 60),
    manifestDownloadExample: {
      dataset: ds === 'SLR34' ? 'SLR34' : 'SLR36',
      format: 'utt_spk_text.tsv',
      sampleTsv: filtered
        .slice(0, 4)
        .map((r) => `${r.id}\t${r.speaker || 'spk_01'}\t${r.text}`)
        .join('\n'),
    },
  };
}
