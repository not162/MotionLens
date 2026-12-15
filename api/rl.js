// Endpoint API GET & POST untuk infrastruktur Reinforcement Learning (PPO, SAC, TD-MPC),
// benchmark terstandar, deteksi regresi otomatis, taksonomi objek, dan ekspor dataset untuk Rust.

import {
  SUPPORTED_RL_ALGORITHMS,
  trainAndBenchmarkAlgorithm,
  runStandardizedComparison,
  compareSampleEfficiency,
  runImitationSuite,
  runProductionOpsReport,
  runBackgroundTransformerPipeline,
  recordResponseFeedback,
  ingestRealTimeCameraCapture,
  runYoloSegRlTrainingPipeline,
  runLoopedTransformerInference,
  getBehindTheScenesSummary,
  detectPolicyRegression,
  exportRustTrainingDataset,
  evaluatePolicyOnSuite,
  screenVoiceWithQcWorker,
  ingestVoiceLabelText,
  runVoiceSixStagePipeline,
  getLatestVoicePipelineSummary,
  getHumanoidCsvStats,
} from '../lib/rl/benchmark.js';
import {
  parseOpenSlrTsvManifest,
  registerCustomVoiceRecord,
  searchPublicAndCustomVoiceDatasets,
} from '../lib/voice/slrPublicCatalog.js';
import { runVoiceNineStagePipeline } from '../lib/voice/voiceNineStageEngine.js';
import { classifyIntonationAndVoiceTopic, VOICE_TOPIC_CLASSES } from '../lib/voice/audioDspCore.js';
import {
  analyzeSundaneseProsodyAndIntonation,
  computeSuwikiMathMetrics,
  loadSuwikiCorpusRows,
  trainAudioWithSundaneseCorpus,
} from '../lib/voice/sundanesePublicCsv.js';
import {
  buildComplianceAttestation,
  purgePimsRecords,
  sanitizeJsonPayload,
  storeLowRetentionComplianceRecord,
  verifyAndOpenPqcEnvelope,
} from '../lib/security/complianceEngine.js';
import {
  applyPostTrainAndRlStep,
  runContinuousBatchingCycle,
  runNtpAndMtpPrediction,
} from '../lib/ml/ntpMtpContinuousBatch.js';
import { runGemma4BehindTheScenesPass } from '../lib/ml/gemma4Architecture.js';
import {
  getRealtime2CoreTrainerStatus,
  ingestAndFinetune2Core8Gb,
} from '../lib/ml/realtimeTrainer2Core.js';
import { SECURITY_HEADERS } from '../lib/security/rateLimiter.js';
import { exportHumanoidTrainingCsv, recordHumanoidCapture } from '../lib/robotics/humanoidCsvLogger.js';
import { runYoloPreprocPipeline } from '../lib/cv/yoloPreproc.js';
import { ingestSegmentationLabelSamples } from '../lib/ml/segLabelTrainer.js';
import { runDeepPatternDetectionPipeline } from '../lib/ml/deepPatternDetector.js';
import { probeDeviceSupport } from '../lib/ml/loopedTransformer.js';
import { computeProbabilisticSegmentationSummary } from '../lib/ml/probabilisticSeg.js';
import { runTriRuntimeHybridPipeline } from '../lib/bridge/triRuntimeBridge.js';
import { summarizeTaxonomyList } from '../lib/taxonomy.js';

function jsonResponse(payload, status = 200) {
  return Response.json(payload, {
    status,
    headers: { ...SECURITY_HEADERS },
  });
}

function getBaselineEval(seed) {
  const baselinePolicy = {
    act(state) {
      const distMeters = state[0] * 5.0;
      const gasPpm = state[2] * 100.0;
      if (distMeters <= 0.8 || gasPpm >= 50) return 0;
      if (distMeters <= 2.0) return 0.22;
      return 0.75 * (1 - 0.35 * state[3]);
    },
  };
  return evaluatePolicyOnSuite(baselinePolicy, { seed: seed + 500 });
}

function handleAction(action, rawParams) {
  const params = sanitizeJsonPayload(rawParams || {});
  const seed = Number.parseInt(params.seed || '42', 10) || 42;
  const algo = String(params.algo || 'world_model_mbpo').toLowerCase();

  if (action === 'overview') {
    return {
      service: 'MotionLens Adaptive Policy Calibration (Reinforcement Learning / RL), World-Model & Rust Bridge Endpoint',
      rlExplanation:
        'RL (Reinforcement Learning) di sini adalah mekanisme kalibrasi bobot dan evaluasi kebijakan berbasis umpan balik yang berjalan di belakang layar; tidak ditampilkan sebagai menu teknis kepada pengguna akhir.',
      algorithms: SUPPORTED_RL_ALGORITHMS,
      endpoints: {
        overview: 'GET /api/rl?action=overview',
        benchmarkAll: 'GET /api/rl?action=benchmark&seed=42',
        worldModel: 'GET /api/rl?action=world_model&seed=42',
        imitationSuite: 'GET /api/rl?action=imitation&seed=42',
        sampleEfficiency: 'GET /api/rl?action=sample_efficiency&seed=42',
        productionOps: 'GET /api/rl?action=production_ops&algo=ppo&seed=42',
        backgroundPipeline: 'GET /api/rl?action=pipeline&good=14&bad=3&seed=42',
        cameraCapture: 'GET /api/rl?action=camera_capture&person=18&hand=10&object=6&motion=22',
        probabilisticSeg: 'GET /api/rl?action=probabilistic_seg&person=18&hand=10&object=6&motion=22',
        deviceSupport: 'GET /api/rl?action=device_support',
        loopedTransformer: 'GET /api/rl?action=transformer&f=72,85,60,78',
        yoloPreproc: 'GET /api/rl?action=yolo_preproc&luma=84&std=31',
        segLabellingTrain: 'GET /api/rl?action=seg_labelling&epochs=16&seed=42',
        deepPattern: 'GET /api/rl?action=deep_pattern&motion=16&hands=1',
        voiceQc: 'GET /api/rl?action=voice_qc&text=mandheg+ojo+maju&strict=false',
        voicePipeline: 'GET /api/rl?action=voice_pipeline&epochs=28&episodes=28',
        voiceIntonationTopic: 'GET /api/rl?action=voice_intonation_topic&text=penelitian+algoritma+sains+dan+teknologi',
        humanoidCsv: 'GET /api/rl?action=humanoid_csv&format=csv',
        responseFeedback: 'GET /api/rl?action=feedback&polarity=good&f=75,86,60,80&score=82',
        behindTheScenesStatus: 'GET /api/rl?action=pretrain&seed=42',
        trainSingle: 'GET /api/rl?action=train&algo=bootstrapped_sac&seed=42',
        regressionCheck: 'GET /api/rl?action=regression&algo=ppo&seed=42',
        exportRustData: 'GET /api/rl?action=export_rust_data&algo=world_model_mbpo&seed=42',
        taxonomy: 'GET /api/rl?action=taxonomy&labels=person,ballpoint,apple,cat',
        suwikiCorpus: 'GET /api/rl?action=suwiki_corpus',
        suwikiTrainAudio: 'POST /api/rl {"action":"suwiki_train_audio","transcript":"..."}',
        ntpMtpBatch: 'GET /api/rl?action=continuous_batch_step&concurrentUsers=32',
        securityAudit: 'GET /api/rl?action=security_audit',
        privacyPurge: 'GET /api/rl?action=privacy_purge',
      },
      rustCliPipeExample:
        'curl -s "https://<domain>/api/rl?action=export_rust_data&algo=world_model_mbpo" | cargo run -- -',
    };
  }

  if (action === 'taxonomy') {
    const labels = String(params.labels || '')
      .split(',')
      .map((s) => s.trim())
      .filter(Boolean);
    return summarizeTaxonomyList(labels);
  }

  if (action === 'world_model') {
    const trained = trainAndBenchmarkAlgorithm('world_model_mbpo', { seed });
    const baseline = getBaselineEval(seed);
    return {
      algorithm: trained.algorithm,
      wallTimeMs: trained.wallTimeMs,
      trainingMetrics: trained.trainingMetrics,
      benchmark: trained.benchmark,
      metricToFieldConnections: trained.metricToFieldConnections,
      regressionReport: detectPolicyRegression(trained.benchmark, baseline),
      sampleEfficiencyComparison: compareSampleEfficiency({ seed }),
    };
  }

  if (action === 'imitation') {
    return runImitationSuite({ seed });
  }

  if (action === 'sample_efficiency') {
    const budget = Number.parseInt(params.budget || '45', 10) || 45;
    return compareSampleEfficiency({ seed, lowBudgetEpisodes: Math.max(20, Math.min(90, budget)) });
  }

  if (action === 'production_ops') {
    const prodAlgo = String(params.algo || 'ppo').toLowerCase();
    return runProductionOpsReport({
      algo: prodAlgo,
      seed,
      telemetryOverrides: Array.isArray(params.telemetryOverrides) ? params.telemetryOverrides : null,
    });
  }

  if (action === 'device_support') {
    return probeDeviceSupport(params.deviceProfile || null);
  }

  if (action === 'probabilistic_seg') {
    return computeProbabilisticSegmentationSummary({
      ratiosPct: params.ratiosPct || {
        person: Number(params.person ?? 15),
        hand: Number(params.hand ?? 8),
        fruit: Number(params.fruit ?? 0),
        living: Number(params.living ?? 0),
        object: Number(params.object ?? 6),
        motion: Number(params.motion ?? 12),
      },
      motionIntensity: Number(params.motion ?? 12),
      handCount: Number(params.hands ?? 1),
    });
  }

  if (action === 'camera_capture') {
    const rawF = Array.isArray(params.f)
      ? params.f.map(Number)
      : (params.f ? String(params.f).split(',').map(Number) : [64, 78, 40, 75]);
    const defaultCapture = Array.isArray(params.captureDataset)
      ? params.captureDataset
      : [{ f: rawF.length === 4 ? rawF : [64, 78, 40, 75], polarity: params.polarity || 'good' }];

    return ingestRealTimeCameraCapture({
      captureDataset: defaultCapture,
      ratiosPct: params.ratiosPct || {
        person: Number(params.person ?? 15),
        hand: Number(params.hand ?? 8),
        fruit: Number(params.fruit ?? 0),
        living: Number(params.living ?? 0),
        object: Number(params.object ?? 6),
        motion: Number(params.motion ?? 14),
      },
      motionIntensity: Number(params.motion ?? 14),
      handCount: Number(params.hands ?? 1),
      objectCounts: params.objectCounts || {},
      faceMetrics: params.faceMetrics || null,
      handMetrics: params.handMetrics || null,
      gesturePattern: params.gesturePattern || 'Statis',
      patternTokens: Array.isArray(params.patternTokens) ? params.patternTokens : null,
      yoloPreprocMeta: params.yoloPreprocMeta || null,
      yoloSegAnnotations: Array.isArray(params.yoloSegAnnotations) ? params.yoloSegAnnotations : [],
      deepPatternStats: params.deepPatternStats || null,
      voiceMetrics: params.voiceMetrics || null,
      classes: Array.isArray(params.classes) ? params.classes : [],
      sourceApp: params.sourceApp || 'motionlens',
      hazardState: params.hazardState || null,
      manualLabels: params.manualLabels || null,
      deviceProfile: params.deviceProfile || null,
      seed,
    });
  }

  if (action === 'voice_qc') {
    const qc = screenVoiceWithQcWorker({
      transcript: String(params.text || params.transcript || 'mandheg ojo maju'),
      acoustic: {
        rms: params.rms != null ? Number(params.rms) : 0.28,
        zcr: params.zcr != null ? Number(params.zcr) : 0.2,
        snrDb: params.snrDb != null ? Number(params.snrDb) : 20,
      },
      hintLocale: String(params.locale || ''),
      strictEnIdOnly: params.strict === 'true' || params.strict === true || Boolean(params.strictEnIdOnly),
    });
    if (params.record !== 'false') {
      ingestVoiceLabelText([qc]);
      recordHumanoidCapture({
        sourceApp: params.sourceApp || 'motionlens',
        captureOrigin: 'realtime_capture',
        faceMetrics: params.faceMetrics || {},
        handMetrics: params.handMetrics || {},
        gesturePattern: params.gesturePattern || 'voice_qc_event',
        motionIntensityPct: Number(params.motion ?? 12),
        classes: Array.isArray(params.classes) ? params.classes : [],
        voiceMetrics: qc,
      });
    }
    return qc;
  }

  if (action === 'voice_pipeline' || action === 'voice_rl') {
    return runVoiceSixStagePipeline({
      samples: Array.isArray(params.samples) ? params.samples : [],
      strictEnIdOnly: params.strict === 'true' || params.strict === true || Boolean(params.strictEnIdOnly),
      epochs: Math.max(8, Math.min(48, Number(params.epochs ?? 32) || 32)),
      rlEpisodes: Math.max(8, Math.min(60, Number(params.episodes ?? 36) || 36)),
      seed,
    });
  }

  if (action === 'slr_search') {
    if (params.manifestTsv) {
      const parsed = parseOpenSlrTsvManifest(params.manifestTsv, params.dataset || 'SLR36');
      for (const item of parsed.slice(0, 32)) {
        registerCustomVoiceRecord({
          ...item,
          transcript: item.text,
          isSynthetic: Boolean(params.isSynthetic),
        });
      }
    }
    return searchPublicAndCustomVoiceDatasets({
      query: params.q || params.query || '',
      dataset: params.dataset || 'ALL',
      includeCustom: params.includeCustom !== 'false',
    });
  }

  if (action === 'voice_custom_record') {
    const saved = registerCustomVoiceRecord({
      transcript: params.transcript || params.text || '',
      dataset: params.dataset || 'SLR36',
      sourceType: params.sourceType || 'custom_user_recording',
      language: params.language || 'id',
      speaker: params.speaker || 'custom_user_mic',
      consentStatus: params.consentStatus || 'USER_EXPLICIT_GRANTED',
      licenseVerified: params.licenseVerified !== false,
      durationMs: params.durationMs != null ? Number(params.durationMs) : 1400,
      sampleRateHz: params.sampleRateHz != null ? Number(params.sampleRateHz) : 16000,
      channels: params.channels != null ? Number(params.channels) : 1,
      profile: params.profile || params.dataset || 'SLR-36',
      isSynthetic: Boolean(params.isSynthetic),
      metrics: params.acoustic || params.metrics || null,
    });
    const pipelineReport = runVoiceNineStagePipeline({
      transcript: saved.text,
      dataset: saved.dataset,
      customDatasetTarget: saved.dataset,
      consentStatus: saved.consent_status,
      sourceType: saved.source_type,
      profile: params.profile,
      acoustic: params.acoustic || {},
      pcmSamples: Array.isArray(params.pcmSamples) ? params.pcmSamples : null,
    });
    saved.quality_score = pipelineReport.stages?.[8]?.realStftQc?.qualityScore ?? pipelineReport.summary?.clarityScore ?? null;
    saved.processing_status = pipelineReport.summary?.trainingBlocked ? 'BLOCKED_BY_QC_OR_CONSENT' : 'COMPLETED';
    if (saved.text && !pipelineReport.summary?.trainingBlocked) {
      ingestVoiceLabelText([
        {
          transcript: saved.text,
          acoustic: {
            rms: pipelineReport.stages[3].rmsBefore,
            snrDb: pipelineReport.stages[2].snrAfterDb,
            durationMs: saved.durationMs,
          },
          isSynthetic: saved.isSynthetic,
        },
      ]);
      recordHumanoidCapture({
        sourceApp: params.sourceApp || 'motionlens-studio',
        captureOrigin: saved.isSynthetic ? 'synthetic_audio' : 'custom_voice_record',
        faceMetrics: params.faceMetrics || {},
        handMetrics: params.handMetrics || {},
        gesturePattern: 'sulih_suara_custom_record',
        motionIntensityPct: Number(params.motion ?? 10),
        voiceMetrics: pipelineReport.stages[9].asr,
      });
    }
    return { savedRecord: saved, nineStagePipeline: pipelineReport };
  }

  if (action === 'voice_9stage') {
    return runVoiceNineStagePipeline({
      query: params.q || params.query || '',
      dataset: params.dataset || 'ALL',
      transcript: params.transcript || params.text || '',
      customDatasetTarget: params.customDatasetTarget || params.dataset,
      consentStatus: params.consentStatus || 'GRANTED',
      licenseVerified: params.licenseVerified !== false,
      sourceType: params.sourceType,
      profile: params.profile,
      splCalibrated: Boolean(params.splCalibrated),
      splCalibrationDb: params.splCalibrationDb != null ? Number(params.splCalibrationDb) : undefined,
      acoustic: params.acoustic || {
        rms: params.rms != null ? Number(params.rms) : 0.16,
        snrDb: params.snrDb != null ? Number(params.snrDb) : undefined,
        zcr: params.zcr != null ? Number(params.zcr) : 0.14,
      },
      pcmSamples: Array.isArray(params.pcmSamples) ? params.pcmSamples : null,
      noiseAlpha: params.noiseAlpha != null ? Number(params.noiseAlpha) : 1.25,
    });
  }

  if (action === 'suwiki_corpus' || action === 'suwiki_math') {
    const mathStats = computeSuwikiMathMetrics();
    const sampleRows = loadSuwikiCorpusRows().slice(0, 15);
    const prosodyPreview = analyzeSundaneseProsodyAndIntonation(
      params.text || params.transcript || sampleRows[0]?.text || ''
    );
    return {
      runtime: 'nodejs',
      corpus: 'SUWIKI_SU (CC BY-SA 4.0)',
      mathMetrics: mathStats,
      prosodyPreview,
      sampleRecords: sampleRows,
    };
  }

  if (action === 'suwiki_train_audio' || action === 'qz_train_audio') {
    const res = trainAudioWithSundaneseCorpus({
      suwikiId: params.suwikiId || params.id,
      transcript: params.transcript || params.text,
      consentStatus: params.consentStatus || 'RESEARCH_OPEN_LICENSE',
      profile: params.profile || 'SLR-36',
      pcmSamples: Array.isArray(params.pcmSamples) ? params.pcmSamples : null,
      noiseAlpha: params.noiseAlpha,
      speakerId: params.speakerId,
    });
    const complianceReceipt = storeLowRetentionComplianceRecord({
      rawSubject: params.speakerId || 'suwiki-trainer',
      purpose: 'sundanese_suwiki_audio_training_qz_qc',
      consentGranted: res.qzWorkerScreen?.consentOk,
      summaryPayload: {
        corpus: res.corpus,
        qzVerdict: res.qzWorkerScreen?.verdict,
        nllAfterAdapted: res.audioTrainingResult?.nllAfterAdapted,
        clarityScore: res.audioTrainingResult?.clarityScore,
      },
    });
    return {
      ...res,
      complianceReceipt,
    };
  }

  if (action === 'security_audit' || action === 'pqc_seal') {
    const attest = buildComplianceAttestation({
      rawClientIp: params.clientIp || 'session-client',
      consentGranted: params.consent !== 'false',
      purpose: params.purpose || 'motionlens_security_audit',
    });
    const stored = storeLowRetentionComplianceRecord({
      rawSubject: params.clientIp || 'session-client',
      purpose: 'pqc_mlkem768_mldsa65_audit',
      consentGranted: true,
      summaryPayload: { sampleMetric: params.text || 'ok', ts: Date.now() },
    });
    const reopened = verifyAndOpenPqcEnvelope(stored.pqcEnvelope);
    return {
      ok: true,
      complianceAttestation: attest,
      sealedEnvelopeMeta: {
        recordId: stored.recordId,
        suite: stored.pqcEnvelope.suite,
        pqcActive: stored.pqcEnvelope.pqcActive,
        sha3Digest32: stored.pqcEnvelope.sha3Digest32,
        ttlSeconds: stored.ttlSeconds,
      },
      envelopeVerifiedAndOpened: reopened.verified,
      decryptedPayload: reopened.payload,
    };
  }

  if (action === 'privacy_purge') {
    return {
      ok: true,
      iso27701Article: 'ISO/IEC 27701 Art. 7.3 Right to Erasure',
      ...purgePimsRecords(params.subjectPseudonym || null),
    };
  }

  if (action === 'gemma4_arch' || action === 'gemma4_pipeline') {
    const rawF = Array.isArray(params.f)
      ? params.f.map(Number)
      : (params.f ? String(params.f).split(',').map(Number) : [68, 82, 60, 78]);
    return runGemma4BehindTheScenesPass({
      transcript: params.transcript || params.text || 'pemantauan gerak dan suara real-time',
      visionRatios: params.ratiosPct || {},
      motionIntensity: Number(params.motion ?? 14),
      acoustic: params.acoustic || { clarityScore: Number(params.clarityScore ?? 84) },
      features: rawF.length === 4 && rawF.every(Number.isFinite) ? rawF : [68, 82, 60, 78],
      numLayers: Math.max(2, Math.min(36, Number.parseInt(params.numLayers || '10', 10) || 10)),
      localPerGlobal: Math.max(1, Math.min(8, Number.parseInt(params.localPerGlobal || '4', 10) || 4)),
      seed,
    });
  }

  if (action === 'ntp_mtp_rl' || action === 'continuous_batch_step') {
    const nUsers = Math.max(1, Math.min(64, Number.parseInt(params.concurrentUsers || params.users || '32', 10) || 32));
    const singleNtp = runNtpAndMtpPrediction({
      transcript: params.transcript || params.text || 'Basa Wamesa nyaéta basa wewengkon anu aya di Indonésia.',
      acoustic: params.acoustic || { clarityScore: params.clarityScore ?? 82 },
    });
    const postRl = applyPostTrainAndRlStep({
      ntpMtpResult: singleNtp,
      clarityScore: params.clarityScore ?? 82,
      intonStability: params.intonStability ?? 84,
    });
    const batch = runContinuousBatchingCycle({
      concurrentUsers: nUsers,
      transcript: params.transcript || params.text || '',
      acoustic: params.acoustic || { clarityScore: params.clarityScore ?? 82 },
    });
    return {
      ok: true,
      ...batch,
      singleSample: { ntpMtp: singleNtp, postRl },
      continuousBatching: batch,
    };
  }

  if (action === 'finetune_2core_8gb' || action === 'finetune_2core') {
    const epochs = Math.max(2, Math.min(48, Number.parseInt(params.epochs || '14', 10) || 14));
    const executePython = params.executePythonSubprocess === true || params.executePython === 'true';
    const requestedFullM = Number(params.requestedFullModelParamsM || 0) || 0;
    const ft = ingestAndFinetune2Core8Gb({
      audioSamples: Array.isArray(params.audioSamples) ? params.audioSamples : [],
      visionSamples: Array.isArray(params.visionSamples) ? params.visionSamples : [],
      epochs,
      executePythonSubprocess: executePython,
      requestedFullModelParamsM: requestedFullM,
    });
    return {
      ...ft,
      endpoint: '/api/rl?action=finetune_2core_8gb',
    };
  }

  if (action === 'finetune_2core_status') {
    return getRealtime2CoreTrainerStatus();
  }

  if (action === 'voice_intonation_topic' || action === 'intonation_topic') {
    const tr = String(params.transcript || params.text || '').trim();
    let f0Series = Array.isArray(params.f0Series) ? params.f0Series.map(Number) : [];
    if (f0Series.length < 2 && (params.f0MeanHz != null || params.f0StdHz != null || params.f0SlopeHzPerSec != null)) {
      const m = Number(params.f0MeanHz ?? 165);
      const sd = Math.max(4, Number(params.f0StdHz ?? 20));
      const sl = Number(params.f0SlopeHzPerSec ?? 0);
      f0Series = [-2, -1, 0, 1, 2].map((k) => Math.max(60, m + k * (sd * 0.55 + sl * 0.015)));
    }
    const classification = classifyIntonationAndVoiceTopic({
      transcript: tr,
      samples: Array.isArray(params.pcmSamples) ? params.pcmSamples : Array.isArray(params.samples) ? params.samples : null,
      sampleRateHz: Number(params.sampleRateHz || 16000),
      f0Series,
      spectralCentroidHz: params.centroidHz != null ? Number(params.centroidHz) : undefined,
      speakingRate: params.speakingRateSps != null ? Number(params.speakingRateSps) : undefined,
      speechRatio: params.speechRatio != null ? Number(params.speechRatio) : undefined,
      profile: params.profile || 'SLR-36',
    });
    return {
      runtime: 'nodejs',
      supportedClasses: VOICE_TOPIC_CLASSES.map((c) => ({ id: c.id, label: c.labelId })),
      classification,
    };
  }

  if (action === 'voice_label_text') {
    const ingested = ingestVoiceLabelText(params.items || params.samples || [{ transcript: params.text || '' }], {
      strictEnIdOnly: Boolean(params.strictEnIdOnly),
    });
    const pipeline = getLatestVoicePipelineSummary();
    return { ingested, pipeline };
  }

  if (action === 'humanoid_csv') {
    const stats = getHumanoidCsvStats();
    return {
      ...stats,
      csvPreview: exportHumanoidTrainingCsv({ limit: 20 }),
      downloadUrl: '/api/rl?action=humanoid_csv&format=csv',
    };
  }

  if (action === 'deep_pattern' || action === 'deep_object_pattern') {
    return runDeepPatternDetectionPipeline({
      detections: Array.isArray(params.detections) ? params.detections : [],
      width: params.width != null ? Number(params.width) : 640,
      height: params.height != null ? Number(params.height) : 480,
      handPresent: params.hands != null ? Number(params.hands) > 0 : Boolean(params.handPresent ?? true),
      facePresent: Boolean(params.facePresent ?? true),
      motionIntensity: params.motion != null ? Number(params.motion) : 16,
      preprocQualityScore: params.preprocQualityScore != null ? Number(params.preprocQualityScore) : 82,
    });
  }

  if (action === 'yolo_preproc') {
    return runYoloPreprocPipeline({
      lumaMean: params.luma != null ? Number(params.luma) : (params.lumaMean ?? 96),
      lumaStd: params.std != null ? Number(params.std) : (params.lumaStd ?? 34),
      width: params.width != null ? Number(params.width) : 640,
      height: params.height != null ? Number(params.height) : 480,
      detections: Array.isArray(params.detections) ? params.detections : [],
      imageB64: params.imageB64 || undefined,
    });
  }

  if (action === 'seg_labelling' || action === 'train_seg_labelling') {
    return runYoloSegRlTrainingPipeline({
      samples: Array.isArray(params.samples) ? params.samples : [],
      preprocMeta: params.preprocMeta || (params.luma != null ? { lumaMean: Number(params.luma), lumaStd: Number(params.std ?? 36) } : null),
      detections: Array.isArray(params.detections) ? params.detections : [],
      ratiosPct: params.ratiosPct || { person: 22, hand: 10, fruit: 6, object: 8, motion: 16 },
      manualLabels: params.manualLabels || null,
      epochs: Math.max(5, Math.min(40, Number(params.epochs ?? 18) || 18)),
      seed,
    });
  }

  if (action === 'seg_label_ingest') {
    return ingestSegmentationLabelSamples({
      samples: Array.isArray(params.samples) ? params.samples : [],
      preprocMeta: params.preprocMeta || null,
      detections: Array.isArray(params.detections) ? params.detections : [],
      ratiosPct: params.ratiosPct || { person: 18, hand: 8, motion: 14 },
      manualLabels: params.manualLabels || null,
    });
  }

  if (action === 'tri_runtime_hybrid' || action === 'gpt4_looped_hybrid') {
    const rawF = Array.isArray(params.f)
      ? params.f.map(Number)
      : (params.f ? String(params.f).split(',').map(Number) : [66, 84, 60, 82]);
    return runTriRuntimeHybridPipeline({
      features: rawF.length === 4 ? rawF : [66, 84, 60, 82],
      motionIntensity: Number(params.motion ?? 14),
      faceMetrics: params.faceMetrics || null,
      handMetrics: params.handMetrics || null,
      gesturePattern: params.gesturePattern || 'Statis',
      patternTokens: Array.isArray(params.patternTokens) ? params.patternTokens : null,
    });
  }

  if (action === 'pipeline') {
    return runBackgroundTransformerPipeline({
      samples: Array.isArray(params.samples) ? params.samples : null,
      goodResponses: params.good !== undefined && params.good !== null ? Number(params.good) : null,
      badResponses: params.bad !== undefined && params.bad !== null ? Number(params.bad) : null,
      deviceProfile: params.deviceProfile || null,
      seed,
    });
  }

  if (action === 'pretrain') {
    return getBehindTheScenesSummary({ seed, deviceProfile: params.deviceProfile || null });
  }

  if (action === 'transformer') {
    const rawF = Array.isArray(params.f)
      ? params.f.map(Number)
      : String(params.f || '70,82,60,80').split(',').map(Number);
    const features = rawF.length === 4 && rawF.every(Number.isFinite) ? rawF : [70, 82, 60, 80];
    return runLoopedTransformerInference(features, { seed });
  }

  if (action === 'feedback') {
    const rawF = Array.isArray(params.f)
      ? params.f.map(Number)
      : (params.f ? String(params.f).split(',').map(Number) : null);
    const features = rawF && rawF.length === 4 && rawF.every(Number.isFinite) ? rawF : null;
    const score = params.score !== undefined && params.score !== null ? Number(params.score) : null;
    return recordResponseFeedback({
      polarity: params.polarity || 'good',
      features,
      score,
      entropy: params.entropy !== undefined && params.entropy !== null ? Number(params.entropy) : null,
      deviceProfile: params.deviceProfile || null,
      seed,
    });
  }

  if (action === 'train') {
    const trained = trainAndBenchmarkAlgorithm(algo, { seed });
    const baseline = getBaselineEval(seed);
    const regression = detectPolicyRegression(trained.benchmark, baseline);
    return {
      algorithm: trained.algorithm,
      wallTimeMs: trained.wallTimeMs,
      trainingMetrics: trained.trainingMetrics,
      benchmark: trained.benchmark,
      metricToFieldConnections: trained.metricToFieldConnections,
      regressionReport: regression,
    };
  }

  if (action === 'benchmark') {
    return runStandardizedComparison({ seed });
  }

  if (action === 'regression') {
    const trained = trainAndBenchmarkAlgorithm(algo, { seed });
    const baseline = getBaselineEval(seed);
    return {
      algorithm: trained.algorithm,
      candidateEval: trained.benchmark,
      baselineEval: baseline,
      regressionReport: detectPolicyRegression(trained.benchmark, baseline),
    };
  }

  if (action === 'export_rust_data') {
    return exportRustTrainingDataset({ algo, seed });
  }

  return null;
}

export default {
  async fetch(request) {
    const url = new URL(request.url, 'http://localhost');

    if (request.method === 'GET') {
      const action = url.searchParams.get('action') || 'overview';
      const params = Object.fromEntries(url.searchParams.entries());
      if (action === 'humanoid_csv' && params.format === 'csv') {
        const csvText = exportHumanoidTrainingCsv({ limit: 512 });
        return new Response(csvText, {
          status: 200,
          headers: {
            'Content-Type': 'text/csv; charset=utf-8',
            'Content-Disposition': 'attachment; filename="humanoid_multimodal_training.csv"',
            'Cache-Control': 'no-store',
          },
        });
      }
      const result = handleAction(action, params);
      if (!result) {
        return jsonResponse({ error: `Aksi GET RL tidak dikenal: ${action}` }, 400);
      }
      return jsonResponse(result, 200);
    }

    if (request.method === 'POST') {
      let body = {};
      try {
        const text = await request.text();
        if (text.trim()) body = JSON.parse(text);
      } catch {
        return jsonResponse({ error: 'Body JSON tidak valid.' }, 400);
      }
      const action = body.action || 'benchmark';
      try {
        const result = handleAction(action, body);
        if (!result) {
          return jsonResponse({ error: `Aksi POST RL tidak dikenal: ${action}` }, 400);
        }
        return jsonResponse(result, 200);
      } catch (err) {
        const statusCode = Number(err?.statusCode) || 500;
        return jsonResponse(
          {
            error: err?.message || 'Kesalahan pemrosesan aksi POST RL.',
            consentRejected: Boolean(err?.consentRejected),
            trainingBlocked: statusCode === 403 || Boolean(err?.consentRejected),
          },
          statusCode
        );
      }
    }

    return jsonResponse(
      { error: 'Metode tidak diizinkan. Gunakan GET atau POST.' },
      405
    );
  },
};
