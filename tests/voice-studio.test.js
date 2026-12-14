import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs/promises';
import path from 'node:path';
import vm from 'node:vm';
import { execFileSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const ROOT_DIR = path.resolve(__dirname, '..');

import audioCore, {
  DEFAULT_SLR_PROFILES,
  VOICE_TOPIC_CLASSES,
  classifyIntonationAndVoiceTopic,
  normalizeProfileConfig,
  validateAudioBinaryHeader,
  decodeWavBytes,
  resampleLinear,
  runStftWienerDenoise,
  runCleanNormalization,
  extractAcousticFeatures,
  computeEntropyAndLoad,
  computeWordErrorRatePct,
  computeSiSdrDb,
  runFullNineStageAudioPipeline,
  compareSlr34AndSlr36,
  encodePcmToWavBytes,
  generateFormantSpeechTestFixture,
} from '../lib/voice/audioDspCore.js';

import {
  OPENSLR_CATALOG,
  searchPublicAndCustomVoiceDatasets,
  registerCustomVoiceRecord,
  resetCustomVoiceRecordsForTest,
  validateDatasetConsentAndLicense,
} from '../lib/voice/slrPublicCatalog.js';

import rlHandler from '../api/rl.js';
import analyzeHandler from '../api/analyze.js';

test('TEST A: Ingest dataset audio publik Indonesia & pemisahan tegas hasil pencarian teks vs rekaman audio', async () => {
  resetCustomVoiceRecordsForTest();
  assert.ok(OPENSLR_CATALOG.SLR36 && OPENSLR_CATALOG.SLR34 && OPENSLR_CATALOG.MOZILLA_CV_ID && OPENSLR_CATALOG.FLEURS_ID);

  const searchAll = searchPublicAndCustomVoiceDatasets({ dataset: 'ALL' });
  assert.ok(searchAll.publicAudioCount >= 4, 'Harus ada entri audio publik resmi');
  assert.ok(searchAll.publicScriptOnlyCount >= 4, 'Harus ada entri teks skrip terpisah');

  for (const audioItem of searchAll.publicAudioDatasets) {
    assert.equal(audioItem.itemType, 'public_audio_sample');
    assert.equal(audioItem.hasAudioBuffer, true);
    assert.ok(audioItem.license && audioItem.provenance && audioItem.speaker);
  }
  for (const scriptItem of searchAll.publicTextScripts) {
    assert.equal(scriptItem.itemType, 'text_script_only');
    assert.equal(scriptItem.hasAudioBuffer, false);
  }

  const mcvItem = searchAll.publicAudioDatasets.find((x) => x.dataset === 'MOZILLA_CV_ID');
  assert.ok(mcvItem, 'Mozilla Common Voice ID harus ditemukan');
  const fix = generateFormantSpeechTestFixture(mcvItem.fixtureFreqHz, mcvItem.durationSec, mcvItem.sampleRateHz, mcvItem.fixtureNoiseAmp);
  const res = runFullNineStageAudioPipeline({
    samples: fix.samples,
    sampleRateHz: fix.sampleRateHz,
    sourceType: 'public_dataset',
    datasetName: mcvItem.dataset,
    speakerId: mcvItem.speaker,
    transcript: mcvItem.text,
    consentStatus: mcvItem.consentStatus,
    licenseVerified: true,
    profile: 'SLR-36',
  });
  assert.equal(res.stages[1].licenseStatus, 'OPEN_LICENSE_VERIFIED');
  assert.equal(res.stages[1].consentValid, true);
  assert.equal(res.stages[5].isAuthenticHumanRecording, false);
});

test('TEST B: Perekaman mikrofon kustom (AudioWorkletProcessor capture + pause/resume + resample)', async () => {
  const workletSrc = await fs.readFile(path.join(ROOT_DIR, 'worker', 'audio-worklet-processor.js'), 'utf8');
  let postedChunks = [];
  const baseScope = {
    AudioWorkletProcessor: class {
      constructor() {
        this.port = {
          onmessage: null,
          postMessage: (m) => postedChunks.push(m),
        };
      }
    },
    registerProcessor: (name, cls) => {
      baseScope._registeredName = name;
      baseScope._cls = cls;
    },
    sampleRate: 48000,
    currentTime: 0.25,
    Float32Array,
  };
  vm.runInNewContext(workletSrc, baseScope);
  assert.equal(baseScope._registeredName, 'motionlens-capture-processor');

  const proc = new baseScope._cls({ processorOptions: { chunkSize: 256 } });
  const frame128 = new Float32Array(128).fill(0.15);
  proc.process([[frame128]]);
  assert.equal(postedChunks.length, 0);
  proc.process([[frame128]]);
  assert.equal(postedChunks.length, 1);
  assert.equal(postedChunks[0].type, 'AUDIO_CHUNK');
  assert.ok(postedChunks[0].rms > 0.14);

  // Uji pause & resume worklet
  proc.port.onmessage({ data: { type: 'SET_PAUSED', paused: true } });
  proc.process([[frame128]]);
  proc.process([[frame128]]);
  assert.equal(postedChunks.length, 1, 'Worklet harus mengabaikan input saat dijeda');

  proc.port.onmessage({ data: { type: 'SET_PAUSED', paused: false } });
  proc.process([[frame128]]);
  proc.process([[frame128]]);
  assert.equal(postedChunks.length, 2, 'Worklet harus melanjutkan perekaman setelah resume');

  // Resample 48k -> 16k
  const fix48k = generateFormantSpeechTestFixture(160, 0.5, 48000, 0.01);
  const down16k = resampleLinear(fix48k.samples, 48000, 16000);
  assert.ok(Math.abs(down16k.length - 8000) <= 2);
});

test('TEST C: Validasi unggah audio pengguna (magic bytes WAV/FLAC/OGG/WebM/MP3 & tolak spoof ekstensi)', () => {
  // 1. Spoof teks berkedok .wav harus ditolak
  const fakeWavBytes = new TextEncoder().encode('RIFF fake plain text pretending to be wav audio data here');
  const spoofCheck = validateAudioBinaryHeader(fakeWavBytes, { name: 'spoof.wav', mimeType: 'audio/wav' });
  assert.equal(spoofCheck.valid, false);

  // 2. Ekstensi .wav tapi header sebenarnya FLAC harus ditolak (ketidakcocokan ekstensi & isi biner)
  const flacHeader = new Uint8Array(32);
  flacHeader.set([0x66, 0x4c, 0x61, 0x43, 0x00, 0x00, 0x00, 0x22]); // fLaC
  const mismatchCheck = validateAudioBinaryHeader(flacHeader, { name: 'mismatch.wav', mimeType: 'audio/wav' });
  assert.equal(mismatchCheck.valid, false);

  // 3. FLAC, OGG, MP3, WebM header valid diterima sesuai formatnya
  const flacValid = validateAudioBinaryHeader(flacHeader, { name: 'sample.flac', mimeType: 'audio/flac' });
  assert.equal(flacValid.valid, true);
  assert.equal(flacValid.detectedFormat, 'flac');

  const oggHeader = new Uint8Array(48);
  oggHeader.set([0x4f, 0x67, 0x67, 0x53]); // OggS
  assert.equal(validateAudioBinaryHeader(oggHeader, { name: 'voice.ogg' }).detectedFormat, 'ogg');

  const mp3Header = new Uint8Array(32);
  mp3Header.set([0x49, 0x44, 0x33, 0x03]); // ID3
  assert.equal(validateAudioBinaryHeader(mp3Header, { name: 'voice.mp3' }).detectedFormat, 'mp3');

  const webmHeader = new Uint8Array(32);
  webmHeader.set([0x1a, 0x45, 0xdf, 0xa3]); // EBML
  assert.equal(validateAudioBinaryHeader(webmHeader, { name: 'voice.webm' }).detectedFormat, 'webm');

  // 4. Decode WAV nyata
  const fix = generateFormantSpeechTestFixture(145, 1.0, 16000, 0.01);
  const wavBytes = encodePcmToWavBytes(fix.samples, 16000, 1);
  const wavValid = validateAudioBinaryHeader(wavBytes, { name: 'rekaman.wav', mimeType: 'audio/wav' });
  assert.equal(wavValid.valid, true);
  assert.equal(wavValid.detectedFormat, 'wav');
  assert.equal(wavValid.parsedHeader.sampleRateHz, 16000);
  const decoded = decodeWavBytes(wavBytes);
  assert.equal(decoded.sampleRateHz, 16000);
  assert.equal(decoded.channels, 1);
  assert.equal(decoded.bitDepth, 16);
  assert.equal(decoded.samples.length, fix.samples.length);
});

test('TEST D & TEST E: Konfigurasi independen SLR-36 & SLR-34 dan pemrosesan 9 tahap lengkap', () => {
  const fix = generateFormantSpeechTestFixture(150, 1.4, 16000, 0.02);
  const res36 = runFullNineStageAudioPipeline({
    samples: fix.samples,
    sampleRateHz: 16000,
    profile: 'SLR-36',
    sourceType: 'custom_user_recording',
    consentStatus: 'USER_EXPLICIT_GRANTED',
    transcript: 'rekaman pengujian profil slr tiga puluh enam',
  });
  const res34 = runFullNineStageAudioPipeline({
    samples: fix.samples,
    sampleRateHz: 16000,
    profile: 'SLR-34',
    profileOverrides: { hopLength: 128, frameSize: 400, noiseReductionAlpha: 1.05 },
    sourceType: 'custom_user_recording',
    consentStatus: 'USER_EXPLICIT_GRANTED',
    transcript: 'rekaman pengujian profil slr tiga puluh empat',
  });

  assert.equal(res36.profile.profileId, 'SLR-36');
  assert.equal(res34.profile.profileId, 'SLR-34');
  assert.notEqual(res36.profile.hopLength, res34.profile.hopLength);
  assert.notEqual(res36.profile.frameSize, res34.profile.frameSize);
  assert.equal(res36.stages[4].features.mfcc13.length, 13);
  assert.ok(res36.stages[4].features.spectralCentroidHz > 100);
  assert.equal(res36.stages[6].actualModelFinetuned, false);
  assert.equal(res36.stages[7].actualModelTraining, false);
  assert.equal(res34.stages[5].isAuthenticHumanRecording, true);
  assert.equal(res34.stages[5].dataProvenanceClass, 'HUMAN_RECORD');
});

test('TEST F: Perbandingan reduksi derau (STFT + Wiener filtering vs bising)', () => {
  const cleanFix = generateFormantSpeechTestFixture(150, 1.5, 16000, 0.0);
  const noisyFix = generateFormantSpeechTestFixture(150, 1.5, 16000, 0.045);

  const denoiseRes = runStftWienerDenoise(noisyFix.samples, DEFAULT_SLR_PROFILES['SLR-36']);
  assert.ok(denoiseRes.snrAfterDb > denoiseRes.snrBeforeDb, 'Filter Wiener STFT harus meningkatkan SNR');
  assert.ok(denoiseRes.snrGainDb > 0);
  const siSdrBefore = computeSiSdrDb(noisyFix.samples, cleanFix.samples);
  const siSdrAfter = computeSiSdrDb(denoiseRes.denoisedSamples, cleanFix.samples);
  assert.ok(siSdrAfter >= siSdrBefore, 'SI-SDR terhadap referensi bersih harus membaik atau terjaga setelah denoiser');

  const cmp = compareSlr34AndSlr36(noisyFix.samples, 16000, {
    consentStatus: 'USER_EXPLICIT_GRANTED',
    transcript: 'uji perbandingan reduksi bising',
    cleanReferenceSamples: cleanFix.samples,
  });
  assert.ok(cmp.slr34.metrics && cmp.slr36.metrics);
  assert.ok(['SLR-34', 'SLR-36'].includes(cmp.winnerByQualityScore));
});

test('TEST G: Normalisasi bersih (DC removal, trimming, RMS norm, anti-clipping, raw tidak tertimpa)', () => {
  const base = generateFormantSpeechTestFixture(140, 1.2, 16000, 0.005).samples;
  // Tambahkan DC offset besar +0.12 dan lonjakan clipping di satu sampel
  const corrupted = new Float32Array(base.length);
  for (let i = 0; i < base.length; i += 1) {
    corrupted[i] = Math.max(-1.0, Math.min(1.0, base[i] * 0.4 + 0.12));
  }
  corrupted[8000] = 0.995;
  const rawSnapshot = corrupted.slice();

  const norm = runCleanNormalization(corrupted, 16000, DEFAULT_SLR_PROFILES['SLR-36']);
  // Pastikan buffer raw asli TIDAK tertimpa
  assert.deepEqual(corrupted, rawSnapshot);
  assert.ok(Math.abs(norm.dcOffset - 0.12) < 0.02);
  assert.ok(norm.clippedSamplesBefore >= 1);
  assert.ok(norm.peakAfter <= 0.985, 'Peak limiter harus mencegah hard clipping');
  assert.ok(Math.abs(norm.dbfsAfter - (-20.0)) < 3.5, 'RMS target mendekati -20 dBFS');
});

test('TEST H: Transkripsi ASR, WER nyata, G2P Indonesia, & SPL jujur tanpa kalibrasi', () => {
  const fix = generateFormantSpeechTestFixture(155, 1.4, 16000, 0.01);
  const uncalibrated = runFullNineStageAudioPipeline({
    samples: fix.samples,
    sampleRateHz: 16000,
    consentStatus: 'USER_EXPLICIT_GRANTED',
    transcript: 'selamat pagi sistem aktif sekarang',
    referenceTranscript: 'selamat pagi sistem aktif',
    splCalibrated: false,
  });
  assert.equal(uncalibrated.stages[9].splCalibrated, false);
  assert.equal(uncalibrated.stages[9].splDb, null, 'Tanpa kalibrasi hardware, splDb wajib null/N/A');
  assert.ok(uncalibrated.stages[9].splDisplayText.includes('N/A'));
  assert.equal(uncalibrated.stages[5].wordTimestamps.length, 5);
  assert.ok(uncalibrated.stages[5].phonemeCount > 5);
  assert.ok(uncalibrated.comparisonMetrics.werPct > 0);
  assert.equal(computeWordErrorRatePct('uji suara', 'uji suara'), 0);

  const calibrated = runFullNineStageAudioPipeline({
    samples: fix.samples,
    sampleRateHz: 16000,
    consentStatus: 'USER_EXPLICIT_GRANTED',
    transcript: 'selamat pagi sistem aktif',
    splCalibrated: true,
    splCalibrationDb: 94.0,
  });
  assert.equal(calibrated.stages[9].splCalibrated, true);
  assert.ok(typeof calibrated.stages[9].splDb === 'number' && calibrated.stages[9].splDb > 40);
});

test('TEST I: Latensi terukur komponen (L_total & RTF) + pemisahan Entropi Informasi vs Beban Komputasi', () => {
  const fix = generateFormantSpeechTestFixture(145, 1.5, 16000, 0.015);
  const res = runFullNineStageAudioPipeline({
    samples: fix.samples,
    sampleRateHz: 16000,
    consentStatus: 'USER_EXPLICIT_GRANTED',
    transcript: 'evaluasi latensi dan entropi terpisah',
    captureLatencyMs: 4.2,
    bufferLatencyMs: 1.1,
    asrLatencyMs: 6.5,
  });

  const lat = res.latencyMetrics;
  assert.ok(lat.L_total_ms > 0 && lat.L_VAD_ms > 0 && lat.L_denoise_ms > 0);
  assert.ok(lat.RTF > 0 && lat.RTF < 5, 'RTF wajib terhitung sebagai T_processing / T_audio');

  const ent = res.entropyAndLoad.informationEntropy;
  const load = res.entropyAndLoad.computationalWorkload;
  assert.ok(ent.shannonEntropyBits >= 0);
  assert.ok(ent.conditionalEntropyBits >= 0);
  assert.ok(ent.mutualInformationBits >= 0);
  assert.ok(ent.entropyLoadIndex >= 0 && ent.entropyLoadIndex <= 1);
  assert.equal(load.gpuStatus, 'N/A');
  assert.ok(load.workerLatencyMs > 0);
});

test('TEST J: QC Worker (Q = w1*SNR + w2*Intelligibility + w3*Alignment + w4*Naturalness & PASS/REVIEW/REJECT)', () => {
  const cleanFix = generateFormantSpeechTestFixture(150, 1.5, 16000, 0.008);
  const passRes = runFullNineStageAudioPipeline({
    samples: cleanFix.samples,
    sampleRateHz: 16000,
    consentStatus: 'USER_EXPLICIT_GRANTED',
    transcript: 'suara jernih bahasa indonesia',
  });
  assert.equal(passRes.stages[8].verdict, 'PASS');
  assert.ok(passRes.stages[8].qualityScore >= 50);

  // Audio tanpa transkrip dengan noise moderat -> REVIEW
  const noTextRes = runFullNineStageAudioPipeline({
    samples: cleanFix.samples,
    sampleRateHz: 16000,
    consentStatus: 'USER_EXPLICIT_GRANTED',
    transcript: '',
  });
  assert.equal(noTextRes.stages[8].verdict, 'REVIEW');

  // Audio hening datar / rusak -> REJECT
  const flatZeros = new Float32Array(16000);
  const rejectRes = runFullNineStageAudioPipeline({
    samples: flatZeros,
    sampleRateHz: 16000,
    consentStatus: 'USER_EXPLICIT_GRANTED',
    transcript: '',
  });
  assert.equal(rejectRes.stages[8].verdict, 'REJECT');
});

test('TEST K: Ekspor WAV bersih, metadata JSON, dan integritas PCM 16-bit', () => {
  const fix = generateFormantSpeechTestFixture(160, 1.0, 16000, 0.02);
  const res = runFullNineStageAudioPipeline({
    samples: fix.samples,
    sampleRateHz: 16000,
    consentStatus: 'USER_EXPLICIT_GRANTED',
    transcript: 'ekspor file wav bersih',
  });
  const wav = encodePcmToWavBytes(res.cleanSamples, res.profile.sampleRateHz, 1);
  const hdr = validateAudioBinaryHeader(wav, { name: 'clean.wav', mimeType: 'audio/wav' });
  assert.equal(hdr.valid, true);
  assert.equal(hdr.detectedFormat, 'wav');
  const roundTrip = decodeWavBytes(wav);
  assert.equal(roundTrip.samples.length, res.cleanSamples.length);
});

test('TEST L: Penolakan consent wajib memblokir Stage 8 & pelatihan dataset meski audio jernih', async () => {
  const cleanFix = generateFormantSpeechTestFixture(150, 1.4, 16000, 0.005);
  const denied = runFullNineStageAudioPipeline({
    samples: cleanFix.samples,
    sampleRateHz: 16000,
    consentStatus: 'DENIED',
    transcript: 'rekaman tanpa izin consent',
  });
  assert.equal(denied.stages[1].consentValid, false);
  assert.equal(denied.stages[8].verdict, 'REJECT');
  assert.equal(denied.stages[8].trainingBlocked, true);
  assert.ok(denied.stages[8].reasons.includes('INVALID_OR_MISSING_CONSENT'));

  const checkConsent = validateDatasetConsentAndLicense({ consentStatus: 'MISSING', licenseVerified: true });
  assert.equal(checkConsent.blocked, true);

  assert.throws(
    () => registerCustomVoiceRecord({ transcript: 'tanpa izin', consentStatus: 'DENIED' }),
    /ditolak/i
  );

  const apiDenied = await rlHandler.fetch(
    new Request('https://localhost/api/rl', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        action: 'voice_9stage',
        dataset: 'SLR36',
        consentStatus: 'DENIED',
        transcript: 'coba latih tanpa izin',
      }),
    })
  );
  const apiJson = await apiDenied.json();
  assert.equal(apiJson.summary.consentValid, false);
  assert.equal(apiJson.summary.trainingBlocked, true);
  assert.equal(apiJson.stages[8].verdict, 'REJECT');

  const apiCustomDenied = await rlHandler.fetch(
    new Request('https://localhost/api/rl', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        action: 'voice_custom_record',
        dataset: 'SLR36',
        consentStatus: 'DENIED',
        transcript: 'coba simpan tanpa izin',
      }),
    })
  );
  assert.equal(apiCustomDenied.status, 403);
  const apiCustomDeniedJson = await apiCustomDenied.json();
  assert.equal(apiCustomDeniedJson.consentRejected, true);
  assert.equal(apiCustomDeniedJson.trainingBlocked, true);
});

test('TEST M: Penanganan penolakan izin mikrofon & mode riset ter-disable secara default di UI', async () => {
  const html = await fs.readFile(path.join(ROOT_DIR, 'index.html'), 'utf8');
  assert.ok(html.includes('izin mikrofon ditolak'), 'Pesan kesalahan penolakan mikrofon harus tersedia');
  assert.ok(html.includes('navigator.mediaDevices?.getUserMedia'), 'Harus memeriksa dukungan getUserMedia');
  assert.ok(html.includes('id="studioResearchFieldset" class="research-fieldset collapsed" disabled'));
  assert.ok(html.includes('id="dubPauseBtn" type="button" disabled'));
  assert.ok(html.includes('id="dubResumeBtn" type="button" disabled'));
  assert.ok(html.includes('id="dubStopRecordBtn" type="button" class="btn-danger" disabled'));
  assert.ok(html.includes('id="dubDeleteRecordBtn" type="button" disabled'));
  assert.ok(html.includes('id="dubRerecordBtn" type="button" disabled'));
});

test('TEST N: Kegagalan Worker (pesan tak valid & fault simulasi) serta pemulihan penuh', async () => {
  const workerSrc = await fs.readFile(path.join(ROOT_DIR, 'worker', 'qc-voice-worker.js'), 'utf8');
  const events = [];
  const createCtx = () => {
    const ctx = {
      MotionLensAudioCore: audioCore,
      postMessage(msg) {
        events.push(msg);
      },
      performance,
      Float32Array,
      Uint8Array,
    };
    ctx.self = ctx;
    vm.runInNewContext(workerSrc, ctx);
    return ctx;
  };

  const w1 = createCtx();
  // 1. Pesan korup -> WORKER_ERROR tanpa melempar uncaught exception
  w1.onmessage({ data: { requestId: 'bad-1' } });
  assert.equal(events.at(-1).type, 'WORKER_ERROR');
  assert.equal(events.at(-1).requestId, 'bad-1');

  // 2. Simulasi crash/fault -> WORKER_ERROR eksplisit
  w1.onmessage({ data: { type: 'SIMULATE_FAULT', requestId: 'fault-1', payload: { reason: 'uji pemulihan' } } });
  assert.equal(events.at(-1).type, 'WORKER_ERROR');
  assert.match(events.at(-1).error, /uji pemulihan/i);

  // 3. Pemulihan instance Worker baru dan eksekusi 9 tahap & perbandingan profil
  const w2 = createCtx();
  const fix = generateFormantSpeechTestFixture(148, 1.2, 16000, 0.018);
  w2.onmessage({
    data: {
      type: 'PROCESS_NINE_STAGE_AUDIO',
      requestId: 'ok-9stage',
      payload: {
        samples: Array.from(fix.samples),
        sampleRateHz: 16000,
        profile: 'SLR-36',
        consentStatus: 'USER_EXPLICIT_GRANTED',
        transcript: 'pemulihan worker berhasil',
      },
    },
  });
  const nineMsg = events.at(-1);
  assert.equal(nineMsg.type, 'NINE_STAGE_AUDIO_RESULT');
  assert.equal(nineMsg.requestId, 'ok-9stage');
  assert.equal(nineMsg.payload.ok, true);
  assert.equal(nineMsg.payload.stages[8].verdict, 'PASS');

  w2.onmessage({
    data: {
      type: 'COMPARE_SLR_PROFILES',
      requestId: 'ok-cmp',
      payload: {
        samples: Array.from(fix.samples),
        sampleRateHz: 16000,
        consentStatus: 'USER_EXPLICIT_GRANTED',
        transcript: 'perbandingan dua profil',
      },
    },
  });
  const cmpMsg = events.at(-1);
  assert.equal(cmpMsg.type, 'SLR_COMPARE_RESULT');
  assert.ok(cmpMsg.payload.slr34.metrics && cmpMsg.payload.slr36.metrics);
});

test('TEST O: Klasifikasi Lafal 4 Topik + Intonasi Deterministik-Probabilistik lintas JS, Python, Rust, Go & UI Publik Sederhana', async () => {
  assert.equal(VOICE_TOPIC_CLASSES.length, 4);
  const expectedIds = [
    'news_general_umum_sosialita',
    'stem_science_tech',
    'humor_society_fantasy_music',
    'political_law_rights',
  ];
  assert.deepEqual(VOICE_TOPIC_CLASSES.map((c) => c.id), expectedIds);

  const cases = [
    {
      topic: 'news_general_umum_sosialita',
      text: 'laporan berita terkini acara publik gaya hidup sosialita dan wisata kota hari ini',
      f0: [162, 165, 168, 166, 164, 167, 165],
      centroidHz: 1620,
      speakingRate: 3.9,
    },
    {
      topic: 'stem_science_tech',
      text: 'analisis algoritma sains teknologi komputer fisika kuantum dan kalibrasi sensor sistem',
      f0: [150, 151, 152, 151, 150, 152, 151],
      centroidHz: 2250,
      speakingRate: 4.5,
    },
    {
      topic: 'humor_society_fantasy_music',
      text: 'cerita komedi lucu hiburan sosial konser musik fantasi naga dan sihir melodi lagu',
      f0: [120, 210, 155, 240, 135, 225, 180],
      centroidHz: 1920,
      speakingRate: 4.2,
    },
    {
      topic: 'political_law_rights',
      text: 'kebijakan politik konstitusi hukum regulasi parlemen pemilu keadilan dan hak asasi warga',
      f0: [130, 145, 165, 190, 210, 228, 245],
      centroidHz: 1520,
      speakingRate: 3.5,
    },
  ];

  const fix = generateFormantSpeechTestFixture(168, 1.0, 16000, 0.014);
  for (const tc of cases) {
    const jsRes = classifyIntonationAndVoiceTopic({
      transcript: tc.text,
      samples: fix.samples,
      f0Series: tc.f0,
      spectralCentroidHz: tc.centroidHz,
      speakingRate: tc.speakingRate,
    });
    assert.equal(jsRes.predictedTopicId, tc.topic);
    const postSum = Object.values(jsRes.classPosteriors).reduce((a, b) => a + b, 0);
    assert.ok(Math.abs(postSum - 1.0) < 0.01, `Softmax posterior harus berjumlah ~1 (dapat ${postSum})`);
    assert.ok(jsRes.probabilisticMetrics.shannonEntropyBits >= 0);
    assert.ok(jsRes.probabilisticMetrics.klDivergenceFromUniformBits >= 0);
    assert.ok(jsRes.intonationTesting.excursionSemitones >= 0);

    const apiRes = await rlHandler.fetch(
      new Request(
        `https://localhost/api/rl?action=voice_intonation_topic&text=${encodeURIComponent(tc.text)}&f0MeanHz=${tc.f0[0]}&f0StdHz=24&centroidHz=${tc.centroidHz}`
      )
    );
    assert.equal(apiRes.status, 200);
    const apiJson = await apiRes.json();
    assert.equal(apiJson.classification.predictedTopicId, tc.topic);
  }

  // Pastikan POST /api/analyze menerima metrik suara & mengikutsertakan tool/hasil voiceIntonationTopic
  const analyzeSrc = await fs.readFile(path.join(ROOT_DIR, 'api', 'analyze.js'), 'utf8');
  assert.ok(analyzeSrc.includes('analyze_voice_intonation_and_topic'));
  assert.ok(analyzeSrc.includes('voiceIntonationTopic'));
  const analyzeOverview = await analyzeHandler.fetch(new Request('https://localhost/api/analyze?action=overview'));
  assert.equal(analyzeOverview.status, 200);

  // Paritas Python NumPy (python/voice_9stage_entropy.py) untuk 4 kelas + regresi kontur F0
  const pyScript = `
import json, sys
sys.path.insert(0, 'python')
from voice_9stage_entropy import analyze_intonation_and_topic_python
cases = ${JSON.stringify(cases)}
out = []
for c in cases:
    r = analyze_intonation_and_topic_python({
        'transcript': c['text'],
        'f0Contour': c['f0'],
        'centroidHz': c['centroidHz'],
        'speakingRateSps': c['speakingRate'],
    })
    out.append(r)
print(json.dumps(out))
`;
  const pyOut = JSON.parse(execFileSync('python', ['-c', pyScript], { encoding: 'utf8', timeout: 20000 }).trim());
  assert.equal(pyOut.length, 4);
  for (let i = 0; i < 4; i += 1) {
    assert.equal(pyOut[i].topicId, cases[i].topic);
    const pySum = Object.values(pyOut[i].posteriors).reduce((a, b) => a + b, 0);
    assert.ok(Math.abs(pySum - 1.0) < 0.01);
    assert.ok(pyOut[i].probabilistic.klDivergenceFromU >= 0);
  }

  // Paritas Rust, Go & Python FastAPI bridge sources
  const rustSrc = await fs.readFile(path.join(ROOT_DIR, 'rust-service', 'src', 'voice_entropy.rs'), 'utf8');
  const rustMain = await fs.readFile(path.join(ROOT_DIR, 'rust-service', 'src', 'main.rs'), 'utf8');
  const goVoice = await fs.readFile(path.join(ROOT_DIR, 'go-ai', 'voice_ai.go'), 'utf8');
  const goMain = await fs.readFile(path.join(ROOT_DIR, 'go-ai', 'main.go'), 'utf8');
  const pyMain = await fs.readFile(path.join(ROOT_DIR, 'py-service', 'main.py'), 'utf8');
  for (const id of expectedIds) {
    assert.ok(rustSrc.includes(id), `Rust harus memuat kelas ${id}`);
    assert.ok(goVoice.includes(id), `Golang harus memuat kelas ${id}`);
  }
  assert.ok(rustMain.includes('/api/rust/voice-intonation'));
  assert.ok(goVoice.includes('callRustIntonationBridge') && goVoice.includes('handleGoVoiceIntonation'));
  assert.ok(goMain.includes('analyze_voice_intonation_and_topic') && goMain.includes('/api/go/voice-intonation'));
  assert.ok(pyMain.includes('/api/py/voice-intonation'));

  // Audit penyederhanaan UI publik MotionLens (tidak ada label Web Worker / QC Worker / Cache Model / telemetri bertumpuk)
  const html = await fs.readFile(path.join(ROOT_DIR, 'index.html'), 'utf8');
  assert.ok(html.includes('id="technicalTelemetryMeta" class="telemetry-meta" hidden'));
  assert.ok(html.includes('id="technicalTelemetryGroup" hidden'));
  assert.ok(!html.includes('Siap (Web Worker)'));
  assert.ok(!html.includes('Siap (Cache Worker)'));
  assert.ok(!html.includes('Cache Model: Memeriksa'));
  assert.ok(!html.includes('Pelatihan diblokir oleh QC Worker'));
  assert.ok(!html.includes('REJECT: INVALID_OR_MISSING_CONSENT'));
});
