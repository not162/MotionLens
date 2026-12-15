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
import webHandler from '../api/web.js';
import {
  loadSuwikiCorpusRows,
  loadSuwikiGenerationEvalRows,
  computeSuwikiMathMetrics,
  analyzeSundaneseProsodyAndIntonation,
  trainAudioWithSundaneseCorpus,
} from '../lib/voice/sundanesePublicCsv.js';
import {
  HTML_CSP_POLICY,
  OWASP_SECURITY_HEADERS,
  buildComplianceAttestation,
  getPqcCapabilities,
  pseudonymizeIdentifier,
  purgePimsRecords,
  sanitizeJsonPayload,
  sealPqcComplianceEnvelope,
  storeLowRetentionComplianceRecord,
  sweepExpiredPimsRecords,
  verifyAndOpenPqcEnvelope,
} from '../lib/security/complianceEngine.js';
import {
  runNtpAndMtpPrediction,
  applyPostTrainAndRlStep,
  runContinuousBatchingCycle,
  resetContinuousBatchStateForTest,
} from '../lib/ml/ntpMtpContinuousBatch.js';
import {
  applyGemma4GlobalKVSharing,
  applyGemma4LogitSoftCap,
  applyProportionalRoPE,
  buildInterleavingSchedule,
  runGemma4BehindTheScenesPass,
} from '../lib/ml/gemma4Architecture.js';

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

test('TEST P: Korpus Bahasa Sunda SuWiki CSV (NLL, PPL, Generasi Sebelum/Sesudah) + Intonasi + QZ/QC Train Audio + Groq Translate/Reasoning', async () => {
  const corpusRows = loadSuwikiCorpusRows();
  const evalRows = loadSuwikiGenerationEvalRows();
  assert.ok(corpusRows.length >= 300, `Harus memuat >=300 baris SuWiki CSV (dapat ${corpusRows.length})`);
  assert.equal(evalRows.length, 48, 'Dataset evaluasi generasi harus 48 baris (sebelum vs sesudah_finetune)');

  const stats = computeSuwikiMathMetrics();
  assert.ok(stats.meanNllModelLama > 4 && stats.meanNllModelLama < 10);
  assert.ok(stats.geometricPerplexity > 100);
  assert.ok(stats.flaggedReviewCount >= 10);
  assert.ok(stats.generationBenchmark.afterMeaningfulRatePct >= stats.generationBenchmark.beforeMeaningfulRatePct);

  // Pencarian SuWiki muncul sebagai Dataset Publik terotorisasi
  const suSearch = searchPublicAndCustomVoiceDatasets({ dataset: 'SUWIKI_SU' });
  assert.ok(suSearch.totalMatches >= 20);
  assert.ok(suSearch.catalogs.some((c) => c.id === 'SUWIKI_SU' && c.license.includes('CC BY-SA')));

  // Analisis prosodi & intonasi + latihan audio dengan QZ/QC Worker
  const prosody = analyzeSundaneseProsodyAndIntonation('Kumaha kaayaan mesin di Karajaan Singasari ayeuna?');
  assert.equal(prosody.sentenceMode, 'INTEROGATIF');
  assert.ok(prosody.intonationTopic.intonationTesting.pitchSlopeHzPerSec > 0);

  const trained = trainAudioWithSundaneseCorpus({
    transcript: 'Basa Wamesa nyaéta basa wewengkon anu aya di Indonésia.',
    consentStatus: 'RESEARCH_OPEN_LICENSE',
    profile: 'SLR-36',
  });
  assert.equal(trained.ok, true);
  assert.equal(trained.qzWorkerScreen.verdict, 'PASS');
  assert.ok(trained.audioTrainingResult.nllAfterAdapted < trained.audioTrainingResult.nllBefore);

  // Endpoint API GET suwiki_corpus & POST suwiki_train_audio + Groq Sundanese translate/reasoning
  const rlCorpus = await rlHandler.fetch(new Request('https://localhost/api/rl?action=suwiki_corpus&text=Sisindiran+téh+wangunna+mibanda+cangkang+jeung+eusi.'));
  assert.equal(rlCorpus.status, 200);
  const rlCorpusJson = await rlCorpus.json();
  assert.equal(rlCorpusJson.mathMetrics.totalRows, corpusRows.length);

  const rlTrainPost = await rlHandler.fetch(
    new Request('https://localhost/api/rl', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        action: 'suwiki_train_audio',
        transcript: 'Basa Wamesa nyaéta basa wewengkon anu aya di Indonésia.',
        consentStatus: 'RESEARCH_OPEN_LICENSE',
      }),
    })
  );
  assert.equal(rlTrainPost.status, 200);
  const rlTrainJson = await rlTrainPost.json();
  assert.equal(rlTrainJson.ok, true);
  assert.equal(rlTrainJson.complianceReceipt.pqcEnvelope.aad.retentionTtlMs, 45000);

  const trGet = await analyzeHandler.fetch(
    new Request('https://localhost/api/analyze?action=translate_su&text=' + encodeURIComponent('Basa Wamesa nyaéta basa wewengkon anu aya di Indonésia.'))
  );
  assert.equal(trGet.status, 200);
  const trJson = await trGet.json();
  assert.equal(trJson.sourceLanguage, 'su');
  assert.equal(trJson.targetLanguage, 'id');
  assert.ok(typeof trJson.translationAndMean === 'string' && trJson.translationAndMean.length > 10);

  // Cek paritas Python, Golang, dan Rust optimizer
  const pySu = JSON.parse(
    execFileSync(
      'python',
      ['-c', "import json, sys; sys.path.insert(0, 'python'); from voice_9stage_entropy import evaluate_suwiki_csv_math_python; print(json.dumps(evaluate_suwiki_csv_math_python()))"],
      { encoding: 'utf8', timeout: 15000 }
    ).trim()
  );
  assert.equal(pySu.corpus, 'SUWIKI_SU');
  assert.ok(pySu.geometricPerplexity > 50);

  const rustOpt = await fs.readFile(path.join(ROOT_DIR, 'rust-service', 'src', 'optimizer.rs'), 'utf8');
  assert.ok(rustOpt.includes('optimize_low_bandwidth_payload') && rustOpt.includes('evaluate_suwiki_metrics_rust'));
  const goVoice = await fs.readFile(path.join(ROOT_DIR, 'go-ai', 'voice_ai.go'), 'utf8');
  const goMain = await fs.readFile(path.join(ROOT_DIR, 'go-ai', 'main.go'), 'utf8');
  assert.ok(goVoice.includes('handleGoVoiceTranslate') && goMain.includes('handleGoTelemetryIngest') && goMain.includes('writeBandwidthOptimizedJSON'));
});

test('TEST Q: Real-Time Canvas Desimal Tanpa Benda Mati/Hidup, Multi-Device Viewport, & Keamanan OWASP + ISO 27701 + PQC', async () => {
  // 1. Verifikasi UI Object Detection Label (nama + persen desimal, tanpa [Benda Mati]/[Benda Hidup]) & Multi-Device Dimensions
  const html = await fs.readFile(path.join(ROOT_DIR, 'index.html'), 'utf8');
  assert.ok(html.includes('const confidencePct = ((prediction.score || 0) * 100).toFixed(1);'));
  assert.ok(html.includes('const labelText = `${prediction.class} ${confidencePct}%`;'));
  assert.ok(!html.includes('[${tax.categoryLabel} · ${tax.livingLabel}${patternPart}]'));
  assert.ok(html.includes('new ResizeObserver(() => syncViewportDimensions())'));
  assert.ok(html.includes('studioTranslateSuBtn') && html.includes('value="SUWIKI_SU"'));

  // 2. OWASP: Headers & Anti-Prototype Pollution
  const polluted = JSON.parse('{"a": 1, "__proto__": {"polluted": true}, "constructor": {"bad": 1}}');
  const clean = sanitizeJsonPayload(polluted);
  assert.equal(clean.a, 1);
  assert.equal(Object.prototype.hasOwnProperty.call(clean, '__proto__'), false);
  assert.equal(Object.prototype.hasOwnProperty.call(clean, 'constructor'), false);
  assert.ok(OWASP_SECURITY_HEADERS['X-Content-Type-Options'] === 'nosniff');
  assert.ok(HTML_CSP_POLICY.includes("object-src 'none'"));

  const webHtmlRes = await webHandler.fetch(new Request('https://localhost/'));
  assert.equal(webHtmlRes.status, 200);
  assert.ok(webHtmlRes.headers.get('content-security-policy')?.includes("frame-ancestors 'none'"));
  assert.equal(webHtmlRes.headers.get('x-frame-options'), 'DENY');

  // 3. ISO 27701: Pseudonimisasi & Low Retention TTL Expiry + Erasure
  const p1 = pseudonymizeIdentifier('192.168.10.22');
  assert.notEqual(p1, '192.168.10.22');
  assert.ok(p1.startsWith('sub_'));

  purgePimsRecords();
  const stored = storeLowRetentionComplianceRecord({
    rawSubject: '192.168.10.22',
    consentGranted: true,
    summaryPayload: { score: 88.5 },
    ttlMs: 5000,
  });
  assert.equal(stored.activeLowRetentionCount, 1);
  const evictedAfterExpiry = sweepExpiredPimsRecords(Date.now() + 60000);
  assert.ok(evictedAfterExpiry >= 1);

  const auditRes = await rlHandler.fetch(new Request('https://localhost/api/rl?action=security_audit'));
  assert.equal(auditRes.status, 200);
  const auditJson = await auditRes.json();
  assert.equal(auditJson.envelopeVerifiedAndOpened, true);
  assert.equal(auditJson.complianceAttestation.iso27701.rawMediaUploaded, false);

  const purgeRes = await rlHandler.fetch(new Request('https://localhost/api/rl?action=privacy_purge'));
  assert.equal(purgeRes.status, 200);
  const purgeJson = await purgeRes.json();
  assert.equal(purgeJson.remainingCount, 0);

  // 4. PQC Envelope (ML-KEM-768 + ML-DSA-65 + AES-256-GCM + SHA3-512) & Anti-Tamper
  const caps = getPqcCapabilities();
  assert.equal(caps.mlKem768, true, 'Node v24+ harus mengaktifkan ML-KEM-768');
  assert.equal(caps.mlDsa65, true, 'Node v24+ harus mengaktifkan ML-DSA-65');
  const env = sealPqcComplianceEnvelope({ secretMetric: 99.1, suwikiId: 'suwiki_test' });
  const opened = verifyAndOpenPqcEnvelope(env);
  assert.equal(opened.verified, true);
  assert.equal(opened.payload.suwikiId, 'suwiki_test');

  const tampered = { ...env, ciphertextB64: Buffer.from('corrupt').toString('base64') };
  assert.throws(() => verifyAndOpenPqcEnvelope(tampered), /gagal|integritas/i);
  const attest = buildComplianceAttestation({ rawClientIp: '10.0.0.1' });
  assert.equal(attest.pqc.mlKem768, true);
});

test('TEST R: Pipeline Belakang Layar NTP + MTP + Post-Train RL + KV Cache + Continuous Batching (20-50 User), Navbar Studio, & Audit CVE LTS', async () => {
  resetContinuousBatchStateForTest();

  // 1. NTP + MTP (K=4) + Speculative Draft Acceptance
  const ntpMtp = runNtpAndMtpPrediction({
    transcript: 'laporan penelitian fisika kuantum dan algoritma pembelajaran mesin',
    acoustic: { clarityScore: 86, centroidHz: 2150, speakingRateSps: 3.1, handSpeed: 0.04 },
  });
  assert.equal(ntpMtp.multiTokenPrediction.horizonK, 4);
  assert.equal(ntpMtp.multiTokenPrediction.heads.length, 4);
  assert.ok(ntpMtp.multiTokenPrediction.speculativeDraftAcceptRate > 0.45);
  assert.ok(ntpMtp.multiTokenPrediction.estimatedDecodeSpeedup > 1.2);
  assert.ok(ntpMtp.jointLoss > 0);

  // 2. Post-Training (KL-regularized SFT) + RL (GRPO)
  const postRl = applyPostTrainAndRlStep({ ntpMtpResult: ntpMtp, clarityScore: 86, intonStability: 88 });
  assert.equal(postRl.postTraining.method, 'SFT-KL-Regularized-PostTrain');
  assert.equal(postRl.rlOptimization.method, 'GRPO-Continuous-Policy-Gradient');
  const wSum = postRl.rlOptimization.updatedPolicyWeights.reduce((a, b) => a + b, 0);
  assert.ok(Math.abs(wSum - 1.0) < 0.01, `Bobot policy harus ternormalisasi ~1, dapat ${wSum}`);

  // 3. Continuous Batching 20-50 Concurrent Users + Akumulasi Matematika Real-Time + KV Cache Bridge
  const b1 = runContinuousBatchingCycle({ concurrentUsers: 25, transcript: 'punten mangga pariksa kaayaan mesin', acoustic: { clarityScore: 85 } });
  const b2 = runContinuousBatchingCycle({ concurrentUsers: 35, transcript: 'sidang paripurna rancangan undang undang hak hukum', acoustic: { clarityScore: 88 } });
  assert.equal(b1.ok, true);
  assert.equal(b2.concurrencyWindow.concurrentUsers, 35);
  assert.equal(b2.realtimeAccumulatedMath.totalCumulativeUsersProcessed, 60);
  assert.equal(b2.realtimeAccumulatedMath.onlineLossStats.count, 60);
  assert.equal(b2.kvCacheBridge.echoKvReversible, true);
  assert.equal(b2.kvCacheBridge.kvLinkAligned, true);
  assert.ok(b2.kvCacheBridge.dmsCompressionRatio >= 4);
  const dirSum = Object.values(b2.realtimeAccumulatedMath.conjugateDirichletTopicPriors).reduce((a, b) => a + b, 0);
  assert.ok(Math.abs(dirSum - 1.0) < 0.01);

  // 4. Endpoint api/rl & api/analyze integration
  const rlBatchGet = await rlHandler.fetch(new Request('https://localhost/api/rl?action=continuous_batch_step&concurrentUsers=32'));
  assert.equal(rlBatchGet.status, 200);
  const rlBatchJson = await rlBatchGet.json();
  assert.equal(rlBatchJson.ok, true);
  assert.equal(rlBatchJson.concurrencyWindow.concurrentUsers, 32);

  const rlPost = await rlHandler.fetch(
    new Request('https://localhost/api/rl', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        action: 'ntp_mtp_rl',
        concurrentUsers: 40,
        transcript: 'musik gamelan degung sunda harmonis',
        acoustic: { clarityScore: 87 },
      }),
    })
  );
  assert.equal(rlPost.status, 200);
  const rlPostJson = await rlPost.json();
  assert.equal(rlPostJson.concurrencyWindow.concurrentUsers, 40);

  // 5. Python FastAPI/NumPy paritas NTP+MTP+RL Continuous Batch
  const pyOut = JSON.parse(
    execFileSync(
      'python',
      [
        '-c',
        "import json, sys; sys.path.insert(0, 'python'); from voice_9stage_entropy import run_ntp_mtp_rl_continuous_batch_python; print(json.dumps(run_ntp_mtp_rl_continuous_batch_python({'concurrentUsers': 28, 'transcript': 'sains astronomi jeung algoritma komputer', 'clarityScore': 86})))",
      ],
      { encoding: 'utf8', timeout: 20000 }
    ).trim()
  );
  assert.equal(pyOut.runtime, 'python-numpy');
  assert.equal(pyOut.concurrentUsers, 28);
  assert.ok(pyOut.estimatedDecodeSpeedup > 1.0);
  const pyWSum = pyOut.adaptivePolicyWeights.reduce((a, b) => a + b, 0);
  assert.ok(Math.abs(pyWSum - 1.0) < 0.01);

  // 6. Paritas endpoint Rust & Go & Python FastAPI
  const rustOptSrc = await fs.readFile(path.join(ROOT_DIR, 'rust-service', 'src', 'optimizer.rs'), 'utf8');
  const rustMainSrc = await fs.readFile(path.join(ROOT_DIR, 'rust-service', 'src', 'main.rs'), 'utf8');
  const goVoiceSrc = await fs.readFile(path.join(ROOT_DIR, 'go-ai', 'voice_ai.go'), 'utf8');
  const goMainSrc = await fs.readFile(path.join(ROOT_DIR, 'go-ai', 'main.go'), 'utf8');
  const pyMainSrc = await fs.readFile(path.join(ROOT_DIR, 'py-service', 'main.py'), 'utf8');
  assert.ok(rustOptSrc.includes('run_ntp_mtp_continuous_batch_rust'));
  assert.ok(rustMainSrc.includes('/api/rust/ntp-mtp-batch'));
  assert.ok(goVoiceSrc.includes('handleGoContinuousBatch'));
  assert.ok(goMainSrc.includes('/api/go/continuous-batch'));
  assert.ok(pyMainSrc.includes('/api/py/ntp-mtp-batch'));

  // 7. UI: Studio di navbar hamburger (#navDrawer), halaman depan bersih (collapsed secara default)
  const html = await fs.readFile(path.join(ROOT_DIR, 'index.html'), 'utf8');
  assert.ok(html.includes('id="voiceStudioCard" class="card studio-card collapsed"'), 'voiceStudioCard harus collapsed di halaman depan');
  assert.ok(html.includes('id="studioScreenTestNavLink"') && html.includes('/uji-layar.html'), 'Link Studio Uji Layar harus tersedia di hamburger menu');
  assert.ok(html.includes('dispatchBehindTheScenesNtpBatch'), 'Fungsi akumulasi belakang layar NTP+MTP+RL harus terpasang');
  assert.equal(html.includes('const isOpen = Boolean(open) && !isDesktop;'), false, 'Hamburger navbar harus bisa dibuka juga di desktop');

  // 8. Verifikasi dependensi CVE-patched ke versi LTS/terkini bebas kerentanan diketahui
  const hbPkg = JSON.parse(await fs.readFile(path.join(ROOT_DIR, 'hazard-bot', 'package.json'), 'utf8'));
  assert.ok(String(hbPkg.overrides?.zod || '').includes('4.6.7'), 'zod harus dipin >= 4.6.7');
  assert.ok(String(hbPkg.engines?.node || '').includes('24'), 'Node LTS 24.x harus aktif');
  const rustCargo = await fs.readFile(path.join(ROOT_DIR, 'rust-service', 'Cargo.toml'), 'utf8');
  assert.ok(rustCargo.includes('1.0.157'), 'serde_json Cargo harus dipin >= 1.0.157');
  const pyReqs = await fs.readFile(path.join(ROOT_DIR, 'py-service', 'requirements.txt'), 'utf8');
  assert.ok(pyReqs.includes('fastapi>=0.168.0') && pyReqs.includes('anyio>=4.16.0') && pyReqs.includes('numpy>=2.5.5'));
});

test('TEST S: Arsitektur Gemma 4 Belakang Layar (Interleaving + Global Terakhir + K=V + p-RoPE + PLE + MoE + SoftCap) & Perbaikan Kamera/UI/Payload', async () => {
  // 1. Interleaving Layers: Local Sliding Window + Global Attention (lapisan terakhir SELALU Global)
  const sched10 = buildInterleavingSchedule(10, 4, 512);
  assert.equal(sched10.length, 10);
  assert.equal(sched10[sched10.length - 1].kind, 'GLOBAL', 'Lapisan terakhir wajib Global attention');
  const schedOdd = buildInterleavingSchedule(11, 4, 512);
  assert.equal(schedOdd[schedOdd.length - 1].kind, 'GLOBAL', 'Meskipun 11 layer, lapisan terakhir tetap Global');

  // 2. K=V hanya untuk Global attention
  const kVec = [0.8, -0.4, 0.3, 0.9, -0.2, 0.5, 0.1, -0.7];
  const vOther = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8];
  const localKv = applyGemma4GlobalKVSharing(kVec, vOther, { isGlobal: false });
  assert.equal(localKv.kEqualsV, false);
  const globalKv = applyGemma4GlobalKVSharing(kVec, vOther, { isGlobal: true });
  assert.equal(globalKv.kEqualsV, true);
  assert.equal(globalKv.vProjDisabled, true);
  assert.equal(globalKv.kvCosineSimilarity, 1);
  assert.equal(globalKv.maxAbsDiffKV, 0);

  // 3. p-RoPE: rotasi sebagian frekuensi tinggi, pangkas frekuensi rendah, norm terjaga
  const sample16 = Array.from({ length: 16 }, (_, i) => Number((0.4 + i * 0.03).toFixed(4)));
  const pRope = applyProportionalRoPE(sample16, 7, { isGlobal: true, rotaryFraction: 0.25 });
  assert.equal(pRope.mode, 'p-RoPE');
  assert.equal(pRope.rotatedDims, 4);
  assert.equal(pRope.prunedLowFreqDims, 12);
  assert.ok(pRope.normPreservedDiff < 1e-4);
  for (let idx = 4; idx < 16; idx += 1) {
    assert.equal(pRope.rotated[idx], sample16[idx], `Dimensi frekuensi rendah ke-${idx} harus dipangkas rotasinya`);
  }

  // 4. Soft-capping numerik + full Gemma 4 behind-the-scenes pass
  const capped = applyGemma4LogitSoftCap([5, -90, 140], 30.0);
  assert.ok(capped.every((x) => Math.abs(x) <= 30.0));
  const g4 = runGemma4BehindTheScenesPass({
    transcript: 'pantau kamera dan suara secara langsung',
    visionRatios: { person: 25, hand: 10, object: 15, motion: 12 },
    features: [72, 88, 60, 80],
    weights: [0.35, 0.25, 0.2, 0.2],
  });
  assert.equal(g4.interleavingLayers.finalLayerIsAlwaysGlobal, true);
  assert.equal(g4.globalKVSharing.globalLayerKEqualsV, true);
  assert.equal(g4.proportionalRoPE.appliedOnGlobalLayers, true);
  assert.equal(g4.perLayerEmbeddings.enabled, true);
  assert.equal(g4.logitSoftCapping.allBoundedBelowCap, true);
  assert.ok(g4.sparseMoE.activeRoutedExperts === 8 && g4.sparseMoE.totalExperts === 128);

  // 5. Endpoint /api/rl?action=gemma4_arch + continuous_batch_step menyertakan gemma4Architecture
  const rlG4 = await rlHandler.fetch(new Request('https://localhost/api/rl?action=gemma4_arch&numLayers=12'));
  assert.equal(rlG4.status, 200);
  const rlG4Json = await rlG4.json();
  assert.equal(rlG4Json.interleavingLayers.finalLayerKind, 'GLOBAL');
  assert.equal(rlG4Json.globalKVSharing.globalLayerKEqualsV, true);

  // 6. Perbaikan double-counting objectCounts pada camera_capture payload
  const capRes = await rlHandler.fetch(
    new Request('https://localhost/api/rl', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        action: 'camera_capture',
        objectCounts: { uniqueCount: 2, person: 1, fruit: 1, livingOther: 0, nonLiving: 0 },
        motionIntensity: 10,
      }),
    })
  );
  assert.equal(capRes.status, 200);
  const capJson = await capRes.json();
  assert.equal(capJson.humanoidLatestRow.object_count, 2, 'object_count tidak boleh menggandakan uniqueCount');

  // 7. Paritas Python NumPy, Rust, dan Go untuk Gemma 4
  const pyG4 = JSON.parse(
    execFileSync(
      'python',
      ['-c', "import json, sys; sys.path.insert(0, 'python'); from voice_9stage_entropy import run_gemma4_architecture_python; print(json.dumps(run_gemma4_architecture_python({'numLayers': 10})))"],
      { encoding: 'utf8', timeout: 20000 }
    ).trim()
  );
  assert.equal(pyG4.interleavingLayers.finalLayerIsAlwaysGlobal, true);
  assert.equal(pyG4.globalKVSharing.globalLayerKEqualsV, true);
  assert.equal(pyG4.proportionalRoPE.prunedLowFreqDims, 12);

  const rustOptSrc = await fs.readFile(path.join(ROOT_DIR, 'rust-service', 'src', 'optimizer.rs'), 'utf8');
  const rustMainSrc = await fs.readFile(path.join(ROOT_DIR, 'rust-service', 'src', 'main.rs'), 'utf8');
  const goVoiceSrc = await fs.readFile(path.join(ROOT_DIR, 'go-ai', 'voice_ai.go'), 'utf8');
  const goMainSrc = await fs.readFile(path.join(ROOT_DIR, 'go-ai', 'main.go'), 'utf8');
  const pyMainSrc = await fs.readFile(path.join(ROOT_DIR, 'py-service', 'main.py'), 'utf8');
  assert.ok(rustOptSrc.includes('run_gemma4_architecture_rust') && rustMainSrc.includes('/api/rust/gemma4'));
  assert.ok(goVoiceSrc.includes('buildGemma4BehindTheScenesGo') && goMainSrc.includes('/api/go/gemma4'));
  assert.ok(pyMainSrc.includes('/api/py/gemma4'));
  assert.equal(goMainSrc.includes('compactStr = compactStr[:5200]'), false, 'Golang /api/analyze dilarang memotong JSON di tengah');

  // 8. Verifikasi perbaikan UI desktop hamburger, kamera real-time, worker recovery & CSP
  const html = await fs.readFile(path.join(ROOT_DIR, 'index.html'), 'utf8');
  const workerJs = await fs.readFile(path.join(ROOT_DIR, 'worker', 'vision-worker.js'), 'utf8');
  assert.equal(html.includes('if (isDesktop) navDrawerEl.classList.remove(\'open\')'), false, 'syncViewportDimensions tidak boleh menutup menu desktop saat ResizeObserver aktif');
  assert.ok(html.includes('switchWorkerToMainThreadFallback') && html.includes('workerFrameSentAtMs'));
  assert.ok(html.includes("facingMode: { exact: facingMode }"), 'Switch kamera Depan/Belakang wajib coba exact facingMode dulu');
  assert.ok(workerJs.includes("type: 'FRAME_ERROR'"), 'Web Worker wajib melaporkan FRAME_ERROR agar frame lock tidak deadlock');
  assert.ok(HTML_CSP_POLICY.includes('data: blob:'), 'CSP connect-src wajib mendukung data: blob: untuk WASM/MediaPipe');
});

test('TEST T: Fitur Text-to-Speech, Voice, Kamera, Penyederhanaan Studio Audio & Tombol Navigasi Kompak', async () => {
  const html = await fs.readFile(path.join(ROOT_DIR, 'index.html'), 'utf8');

  // 1. Text-to-Speech lengkap (Web Speech Synthesis + pilihan bahasa ID/EN + baca laporan/transkrip + fallback audio)
  assert.ok(html.includes('id="ttsTextInput"') && html.includes('id="ttsSpeakBtn"') && html.includes('id="ttsStopBtn"'));
  assert.ok(html.includes('id="ttsFromAsrBtn"') && html.includes('id="speakAiSummaryBtn"'));
  assert.ok(html.includes('SpeechSynthesisUtterance') && html.includes('window.speechSynthesis'));
  assert.ok(html.includes('speakTextWithTts') && html.includes('stopTtsPlayback'));

  // 2. Akses cepat Kamera, Voice & TTS selalu tersedia dalam bilah kontrol ringkas
  assert.ok(html.includes('id="quickToolbar" class="quick-toolbar"'));
  assert.ok(html.includes('id="quickCamBtn"') && html.includes('id="quickFlipBtn"') && html.includes('id="quickVoiceBtn"') && html.includes('id="quickTtsBtn"'));
  assert.ok(html.includes('id="stageQuickTtsBtn"'));

  // 3. Studio fitur audio dikurangi & disederhanakan: tombol teknis & grid 9 tahap berada di dalam fieldset riset collapsed
  const fieldsetIdx = html.indexOf('id="studioResearchFieldset" class="research-fieldset collapsed" disabled');
  assert.ok(fieldsetIdx > 0);
  const fieldsetChunk = html.slice(fieldsetIdx, html.indexOf('</fieldset>', fieldsetIdx));
  for (const movedId of ['id="dubPauseBtn"', 'id="dubResumeBtn"', 'id="dubPlayRawBtn"', 'id="dubDeleteRecordBtn"', 'id="dubRerecordBtn"', 'id="nineStageGrid"', 'id="dubTelemetryBar"', 'id="slrActiveProfileSelect"']) {
    assert.ok(fieldsetChunk.includes(movedId), `Kontrol studio teknis ${movedId} harus disembunyikan di dalam studioResearchFieldset`);
  }

  // 4. Tombol & navigasi dibuat kompak (tidak terlalu besar: min-height <= 34px, tanpa tombol raksasa 46px/44px penuh)
  assert.ok(html.includes('min-height: 34px;') && html.includes('min-height: 32px;'));
  assert.equal(html.includes('min-height: 46px;'), false, 'Default button tidak boleh memiliki min-height 46px');
  assert.equal(html.includes('.hamburger-btn {\n      min-height: 44px;'), false, 'Hamburger button tidak boleh terlalu besar (44px)');
});

test('TEST U: Fine-Tuning & Pelatihan Audio + Deteksi Objek Real-Time Khusus Build Machine 2 Cores 8 GB RAM', async () => {
  const { ingestAndFinetune2Core8Gb, compute2Core8GbBudget, resetRealtime2CoreTrainerForTest } = await import('../lib/ml/realtimeTrainer2Core.js');
  const { default: bridgeHandler } = await import('../api/bridge.js');

  resetRealtime2CoreTrainerForTest();

  // 1. Verifikasi OOM Guard & Anggaran Memori 2 Cores / 8 GB RAM (8192 MB, batas kerja aman 6144 MB)
  const okBudget = compute2Core8GbBudget({ cpuCores: 2, ramMb: 8192, microBatchSize: 4, imgsz: 320, requestedFullModelParamsM: 0 });
  assert.equal(okBudget.machineSpec.cpuCores, 2);
  assert.equal(okBudget.machineSpec.totalRamMb, 8192);
  assert.equal(okBudget.memoryBudget.safeWorkingBudgetMb, 6144);
  assert.equal(okBudget.memoryBudget.fits2Core8GbBudget, true);
  assert.equal(okBudget.memoryBudget.fullBackboneOomGuardTriggered, false);
  assert.ok(okBudget.memoryBudget.estimatedPeakWorkingMb < 60);

  const blockedLarge = compute2Core8GbBudget({ cpuCores: 2, ramMb: 8192, requestedFullModelParamsM: 3000 });
  assert.equal(blockedLarge.memoryBudget.fullBackboneOomGuardTriggered, true, 'Model penuh 3B param wajib diblokir OOM guard di mesin 2-core 8 GB');

  // 2. Uji Fine-Tuning Online Node JS (Audio + Deteksi Objek Real-Time) & konvergensi loss
  const nodeFt = ingestAndFinetune2Core8Gb({
    audioSamples: [{ transcript: 'penelitian fisika kuantum dan algoritma komputer', rms: 0.23, snrDb: 25, noiseEntropy: 0.25 }],
    visionSamples: [{ class: 'person', score: 0.9, bbox: [100, 40, 200, 320], motionPct: 16, handNear: 1 }],
    epochs: 16,
  });
  assert.equal(nodeFt.ok, true);
  assert.ok(nodeFt.audioFinetune.lossAfter < nodeFt.audioFinetune.lossBefore, 'Loss fine-tuning audio Node harus turun');
  assert.ok(nodeFt.objectDetectionFinetune.lossAfter < nodeFt.objectDetectionFinetune.lossBefore, 'Loss fine-tuning deteksi objek Node harus turun');

  // 3. Uji Python Engine nyata (PyTorch/NumPy 2 threads + SuWiki CSV + AdamW + tracemalloc)
  const pyOut = JSON.parse(
    execFileSync(
      'python',
      [
        path.join(ROOT_DIR, 'python', 'finetune_2core_8gb.py'),
        '--mode',
        'both',
        '--epochs',
        '14',
        '--batch-size',
        '4',
        '--imgsz',
        '320',
      ],
      { encoding: 'utf8', timeout: 60000 }
    ).trim()
  );
  assert.equal(pyOut.ok, true);
  assert.equal(pyOut.resourceBudget.machineSpec.cpuCores, 2);
  assert.equal(pyOut.resourceBudget.threadConfig.torchNumThreads, 2);
  assert.equal(pyOut.resourceBudget.threadConfig.dataLoaderWorkers, 1);
  assert.equal(pyOut.resourceBudget.memoryBudget.fits2Core8GbBudget, true);
  assert.ok(pyOut.audioFinetune.lossAfter < pyOut.audioFinetune.lossBefore, 'Loss fine-tuning audio Python wajib turun');
  assert.ok(pyOut.objectDetectionFinetune.lossAfter < pyOut.objectDetectionFinetune.lossBefore, 'Loss fine-tuning deteksi objek Python wajib turun');
  assert.ok(pyOut.audioFinetune.peakPythonAllocMb < 128 && pyOut.objectDetectionFinetune.peakPythonAllocMb < 128);

  // 4. Uji Endpoint /api/rl & /api/bridge (GET & POST finetune_2core_8gb)
  const rlGet = await rlHandler.fetch(new Request('https://localhost/api/rl?action=finetune_2core_8gb&epochs=12'));
  assert.equal(rlGet.status, 200);
  const rlGetJson = await rlGet.json();
  assert.equal(rlGetJson.ok, true);
  assert.ok(rlGetJson.audioFinetune.lossAfter < rlGetJson.audioFinetune.lossBefore);

  const brPost = await bridgeHandler.fetch(
    new Request('https://localhost/api/bridge', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        action: 'finetune_2core_8gb',
        epochs: 12,
        audioSamples: [{ transcript: 'undang undang hak sipil warga', rms: 0.2, snrDb: 21 }],
        visionSamples: [{ class: 'apple', score: 0.82, motionPct: 10, handNear: 1 }],
      }),
    })
  );
  assert.equal(brPost.status, 200);
  const brJson = await brPost.json();
  assert.equal(brJson.rustVerifiedBridge.rustVerified, true);

  // 5. Verifikasi rute Rust, Golang, Python FastAPI & integrasi real-time di index.html
  const rustOpt = await fs.readFile(path.join(ROOT_DIR, 'rust-service', 'src', 'optimizer.rs'), 'utf8');
  const rustMain = await fs.readFile(path.join(ROOT_DIR, 'rust-service', 'src', 'main.rs'), 'utf8');
  const goVoice = await fs.readFile(path.join(ROOT_DIR, 'go-ai', 'voice_ai.go'), 'utf8');
  const goMain = await fs.readFile(path.join(ROOT_DIR, 'go-ai', 'main.go'), 'utf8');
  const pyMain = await fs.readFile(path.join(ROOT_DIR, 'py-service', 'main.py'), 'utf8');
  const html = await fs.readFile(path.join(ROOT_DIR, 'index.html'), 'utf8');
  assert.ok(rustOpt.includes('run_2core_8gb_finetune_guard_rust') && rustMain.includes('/api/rust/finetune-2core'));
  assert.ok(goVoice.includes('handleGoFinetune2Core') && goMain.includes('/api/go/finetune-2core'));
  assert.ok(pyMain.includes('/api/py/finetune-2core'));
  assert.ok(html.includes('run2Core8GbFinetuneSync') && html.includes('id="finetune2CoreBtn"'));
  const fieldsetIdx = html.indexOf('id="studioResearchFieldset" class="research-fieldset collapsed" disabled');
  assert.ok(html.indexOf('id="finetune2CoreBtn"') > fieldsetIdx, 'Tombol teknis finetune 2-core 8 GB harus tetap terlipat di dalam studioResearchFieldset');
});
