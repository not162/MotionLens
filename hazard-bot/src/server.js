// Server HTTP & handler Web API HazardBot: menggabungkan saluran komunikasi Hybrid PQC,
// penyimpanan & log terenkripsi PQC, evaluasi keselamatan multisensor (ISO/TS 15066 + IEC 61508),
// filter etika real-time + pengawasan LLM (fail-closed), dan biometrik override dengan liveness aktif.

import fs from 'node:fs/promises';
import http from 'node:http';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

import { exportPublicBundle, loadOrCreateIdentity } from './crypto/pqcEngine.js';
import { PqcChannelManager } from './crypto/pqcChannel.js';
import { PqcAuditStorage, getStoragePolicyStatus } from './storage/pqcStorage.js';
import { PqcStateStore } from './storage/pqcStateStore.js';
import { CulturalPolicyManager } from './safety/culturalAlignment.js';
import { evaluateMultisensorSafety } from './safety/multisensorCompliance.js';
import { runGoBridge } from './bridge/goBridge.js';
import { RealTimeEthicalFilter } from './safety/ethicalFilter.js';
import { BiometricOverrideManager } from './safety/biometricOverride.js';
import { summarizeTaxonomyList } from './safety/taxonomy.js';
import {
  SUPPORTED_RL_ALGORITHMS,
  trainAndBenchmarkAlgorithm,
  runStandardizedComparison,
  compareSampleEfficiency,
  runImitationSuite,
  runProductionOpsReport,
  runBackgroundTransformerPipeline,
  recordResponseFeedback,
  runLoopedTransformerInference,
  getBehindTheScenesSummary,
  ingestRealTimeCameraCapture,
  runYoloSegRlTrainingPipeline,
  runDeepPatternDetectionPipeline,
  extractValidatedWeights,
  detectPolicyRegression,
  exportRustTrainingDataset,
  evaluatePolicyOnSuite,
  screenVoiceWithQcWorker,
  ingestVoiceLabelText,
  runVoiceSixStagePipeline,
  getLatestVoicePipelineSummary,
} from './rl/benchmark.js';
import {
  recordHumanoidCapture,
  getHumanoidCsvStats,
  exportHumanoidTrainingCsv,
} from './robotics/humanoidCsvLogger.js';
import { runKvCacheSuiteUnified } from './kv/kvCacheSuite.js';
import { searchPublicAndCustomVoiceDatasets, registerCustomVoiceRecord } from './voice/slrPublicCatalog.js';
import { runVoiceNineStagePipeline } from './voice/voiceNineStageEngine.js';
import { probeDeviceSupport } from './ml/loopedTransformer.js';
import { computeProbabilisticSegmentationSummary } from './ml/probabilisticSeg.js';
import { PythonSensorBridge } from './worker/pythonBridge.js';
import { runRustBridge } from './bridge/rustBridge.js';
import { runTriRuntimeHybridPipeline } from './bridge/triRuntimeBridge.js';
import { runComprehensiveAccuracyBenchmark } from './benchmark/accuracy.js';
import { SECURITY_HEADERS, buildRateLimitHeaders, enforceRateLimit } from './security/rateLimiter.js';

const READONLY_GET_ACTIONS = new Set(['read_telemetry', 'status_check', 'query_guidance']);

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const PROJECT_ROOT = path.resolve(__dirname, '..');

const MAX_BODY_BYTES = 2 * 1024 * 1024;

function sendJson(res, statusCode, payload, extraHeaders = {}) {
  const body = JSON.stringify(payload);
  res.writeHead(statusCode, {
    'Content-Type': 'application/json; charset=utf-8',
    ...SECURITY_HEADERS,
    ...extraHeaders,
  });
  res.end(body);
}

async function readJsonBody(req) {
  let totalBytes = 0;
  const chunks = [];
  for await (const chunk of req) {
    totalBytes += chunk.length;
    if (totalBytes > MAX_BODY_BYTES) {
      const err = new Error('Ukuran payload melebihi batas maksimal 2 MB.');
      err.statusCode = 413;
      throw err;
    }
    chunks.push(chunk);
  }
  const raw = Buffer.concat(chunks).toString('utf8');
  if (!raw.trim()) return {};
  try {
    return JSON.parse(raw);
  } catch {
    const err = new Error('Body JSON tidak valid.');
    err.statusCode = 400;
    throw err;
  }
}

export async function createHazardBotContext(options = {}) {
  const rootDir = options.rootDir || PROJECT_ROOT;
  const vaultDir = options.vaultDir || path.join(rootDir, '.pqc-vault');
  const policyFile = options.policyFile || path.join(rootDir, 'config', 'cultural-policies.json');
  const pythonScript = options.pythonScript || path.join(rootDir, 'python', 'sensor_worker.py');

  const isServerless = Boolean(process.env.VERCEL);
  const identity = await loadOrCreateIdentity(vaultDir, {
    allowGenerate: options.allowGenerateKeys ?? !isServerless,
  });

  const useBlobState =
    options.useBlobState ?? Boolean(process.env.BLOB_READ_WRITE_TOKEN?.trim() && isServerless);
  const stateStore = new PqcStateStore(identity, { useBlob: useBlobState });
  await stateStore.init();

  const channelManager = new PqcChannelManager(identity, { stateStore });
  const storage = new PqcAuditStorage(vaultDir, identity, {
    requireCloud: options.requireCloud ?? process.env.POLICY_REQUIRE_CLOUD === 'true',
  });
  await storage.init();

  const culturalManager = new CulturalPolicyManager(policyFile, vaultDir, identity);
  await culturalManager.loadAndVerify({
    allowInitialSign: options.allowInitialPolicySign ?? !isServerless,
  });

  const pythonBridge = new PythonSensorBridge(pythonScript);
  const ethicalFilter = new RealTimeEthicalFilter(culturalManager, storage, {
    fetchImpl: options.fetchImpl,
    timeoutMs: options.llmTimeoutMs,
  });
  const biometricManager = new BiometricOverrideManager(
    identity,
    storage,
    pythonBridge,
    culturalManager,
    { stateStore }
  );

  async function getCurrentSafetyStatus(locale) {
    const latestTelemetry = await stateStore.get('safety', 'latest_telemetry');
    return {
      latestTelemetry,
      safetyStatus: evaluateMultisensorSafety(latestTelemetry, culturalManager, { locale }),
    };
  }

  async function dispatchCommand(route, body, { actor = 'operator' } = {}) {
    const locale = culturalManager.resolveLocale(body?.locale);

    if (route === 'status') {
      const policy = getStoragePolicyStatus();
      const [{ safetyStatus }, dataEntries, accessEntries, reviewEntries] = await Promise.all([
        getCurrentSafetyStatus(locale),
        storage.readRawEntries('data_storage'),
        storage.readRawEntries('data_access_log'),
        storage.readRawEntries('review_log'),
      ]);
      return {
        pqcSuite: identity.suite,
        serverFingerprint: identity.fingerprint,
        policy,
        culturalProfile: culturalManager.getProfile(locale),
        safetyStatus,
        recordCounts: {
          data_storage: dataEntries.length,
          data_access_log: accessEntries.length,
          review_log: reviewEntries.length,
        },
      };
    }

    if (route === 'telemetry/evaluate') {
      let telemetry = body.telemetry || body;
      if (Array.isArray(body.framesB64) && body.framesB64.length >= 2) {
        const vision = await pythonBridge.sendCommand({
          command: 'analyze_multisensor_frames',
          framesB64: body.framesB64,
        });
        if (vision?.ok && vision.metrics) {
          telemetry = {
            ...telemetry,
            timestampMs: telemetry.timestampMs ?? Date.now(),
            sensorOnline: telemetry.sensorOnline ?? true,
            collision: {
              distanceMeters: telemetry.collision?.distanceMeters,
              risk: Math.max(
                Number(telemetry.collision?.risk ?? 0),
                Number(vision.metrics.collisionRiskEstimate ?? 0)
              ),
            },
            emotion: telemetry.emotion || vision.metrics.emotion,
            intent: telemetry.intent || vision.metrics.intent,
            visionFlow: vision.metrics,
          };
        }
      }

      await stateStore.set('safety', 'latest_telemetry', telemetry);
      const safetyStatus = evaluateMultisensorSafety(telemetry, culturalManager, { locale });

      // Di Vercel Services, verifikasi tambahan oleh layanan native Rust Core & Python FastAPI
      let rustVerification = null;
      let pythonOrchestration = null;
      if (process.env.RUST_CORE_INTERNAL_URL) {
        try {
          const rResp = await fetch(new URL('/api/rust/hazard/evaluate', process.env.RUST_CORE_INTERNAL_URL), {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ telemetry, locale }),
            signal: AbortSignal.timeout(4500),
          });
          if (rResp.ok) rustVerification = await rResp.json();
        } catch {
          // Layanan Rust internal belum siap
        }
      }
      if (process.env.VISION_INTERNAL_URL) {
        try {
          const pResp = await fetch(new URL('/api/hazard/evaluate', process.env.VISION_INTERNAL_URL), {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ telemetry, locale }),
            signal: AbortSignal.timeout(4500),
          });
          if (pResp.ok) pythonOrchestration = await pResp.json();
        } catch {
          // Layanan Python internal opsional
        }
      }

      const kvCacheSuite = pythonOrchestration?.kvCacheSuite || runKvCacheSuiteUnified({
        taskSummary: `hazard_telemetry:${safetyStatus.state}`,
      });

      recordHumanoidCapture({
        sourceApp: 'hazard-bot',
        captureOrigin: 'realtime_capture',
        faceMetrics: telemetry.faceMetrics || {},
        handMetrics: telemetry.handMetrics || {},
        gesturePattern: telemetry.gesturePattern || 'hazard_multisensor',
        motionIntensityPct: telemetry.visionFlow?.meanFlowMagnitude
          ? Math.min(100, Number(telemetry.visionFlow.meanFlowMagnitude) * 20)
          : 12,
        classes: Array.isArray(telemetry.classes) ? telemetry.classes : ['person'],
        voiceMetrics: safetyStatus.voiceQc || telemetry.voice || null,
        hazardState: safetyStatus.state,
      });

      if (safetyStatus.voiceQc?.transcript) {
        ingestVoiceLabelText([safetyStatus.voiceQc], {
          strictEnIdOnly: Boolean(telemetry.voice?.strictEnIdOnly),
        });
      }

      if (safetyStatus.state !== 'SAFE') {
        await storage.appendEncryptedRecord(
          'data_storage',
          { kind: 'safety_event', safetyStatus, telemetrySummary: telemetry },
          { recordType: 'multisensor_alert', actor }
        );
      }

      return {
        safetyStatus,
        telemetry,
        rustVerification,
        pythonOrchestration,
        kvCacheSuite,
        voicePipeline: getLatestVoicePipelineSummary(),
        humanoidCsvStats: getHumanoidCsvStats(),
      };
    }

    if (route === 'voice/evaluate') {
      const latestTelemetry = (await stateStore.get('safety', 'latest_telemetry')) || {};
      const voiceQc = screenVoiceWithQcWorker({
        transcript: String(body.transcript || body.text || ''),
        acoustic: body.acoustic || {},
        hintLocale: body.hintLocale || locale,
        strictEnIdOnly: Boolean(body.strictEnIdOnly),
      });
      if (voiceQc.transcript) {
        ingestVoiceLabelText([voiceQc], { strictEnIdOnly: Boolean(body.strictEnIdOnly) });
      }
      const mergedTelemetry = {
        ...latestTelemetry,
        timestampMs: Date.now(),
        sensorOnline: latestTelemetry.sensorOnline ?? true,
        voice: voiceQc,
        faceMetrics: body.faceMetrics || latestTelemetry.faceMetrics || {},
        handMetrics: body.handMetrics || latestTelemetry.handMetrics || {},
        gesturePattern: body.gesturePattern || latestTelemetry.gesturePattern || 'voice_realtime_fusion',
      };
      await stateStore.set('safety', 'latest_telemetry', mergedTelemetry);
      const safetyStatus = evaluateMultisensorSafety(mergedTelemetry, culturalManager, { locale });
      const humanoidRow = recordHumanoidCapture({
        sourceApp: 'hazard-bot',
        captureOrigin: 'realtime_capture',
        faceMetrics: mergedTelemetry.faceMetrics,
        handMetrics: mergedTelemetry.handMetrics,
        gesturePattern: mergedTelemetry.gesturePattern,
        motionIntensityPct: Number(body.motionIntensityPct ?? 14),
        classes: Array.isArray(body.classes) ? body.classes : ['person'],
        voiceMetrics: voiceQc,
        hazardState: safetyStatus.state,
      });
      await storage.appendEncryptedRecord(
        'data_storage',
        { kind: 'voice_multimodal_capture', voiceQc, safetyState: safetyStatus.state, humanoidRow },
        { recordType: 'voice_multimodal_event', actor }
      );
      return {
        voiceQc,
        safetyStatus,
        multimodalFusion: safetyStatus.multimodalFusion,
        voicePipeline: runVoiceSixStagePipeline({ epochs: 28, rlEpisodes: 28, seed: 42 }),
        humanoidCsvStats: getHumanoidCsvStats(),
      };
    }

    if (route === 'humanoid/record') {
      const row = recordHumanoidCapture({
        ...body,
        sourceApp: body.sourceApp || 'hazard-bot',
        captureOrigin: 'realtime_capture',
      });
      return { row, stats: getHumanoidCsvStats() };
    }

    if (route === 'kv/optimize' || route === 'kv/benchmark') {
      return runKvCacheSuiteUnified(body || {});
    }

    if (route === 'voice/slr-search') {
      return searchPublicAndCustomVoiceDatasets({
        query: body.q || body.query || '',
        dataset: body.dataset || 'ALL',
      });
    }

    if (route === 'voice/9stage' || route === 'voice/custom-record') {
      const savedRecord = route === 'voice/custom-record' || body.saveCustomRecord
        ? registerCustomVoiceRecord({
            transcript: body.transcript || body.text || '',
            dataset: body.dataset || 'SLR36',
            speaker: body.speaker || body.operatorId || 'operator_mic',
            isSynthetic: Boolean(body.isSynthetic),
          })
        : null;
      const nineStage = runVoiceNineStagePipeline({
        query: body.q || body.query || '',
        dataset: body.dataset || 'ALL',
        transcript: savedRecord?.text || body.transcript || body.text || '',
        acoustic: body.acoustic || {},
      });
      return savedRecord ? { savedRecord, ...nineStage } : nineStage;
    }

    if (route === 'action/evaluate') {
      const { safetyStatus } = await getCurrentSafetyStatus(locale);
      const hasValidOverride = biometricManager.verifyOverrideToken(
        body.overrideToken,
        body.actionType
      );
      const evaluation = await ethicalFilter.evaluateWithLlmOversight({
        actionType: body.actionType,
        commandText: body.commandText,
        safetyStatus,
        locale,
        actor,
        hasValidOverride,
        voiceQc: safetyStatus?.voiceQc || body.voiceQc || null,
      });
      const featuresVec = [
        safetyStatus?.inSafeZone ? 78 : 25,
        Math.round((safetyStatus?.maxSpeedRatio ?? 0.5) * 100),
        evaluation.decision === 'ALLOW' ? 80 : 40,
        hasValidOverride ? 95 : 50,
      ];
      const calibration = recordResponseFeedback({
        polarity: evaluation.decision === 'BLOCK' ? 'bad' : 'good',
        features: featuresVec,
        seed: 42,
      });
      const validatedWeights = extractValidatedWeights(calibration);
      const rustAiBridge = runRustBridge({
        mode: 'training_to_ai',
        features: featuresVec,
        weights: validatedWeights,
      });
      return {
        evaluation,
        safetyStatus,
        overrideVerified: hasValidOverride,
        behindTheScenes: {
          modelType: 'LoopedTransformerMini',
          status: calibration.status,
          validatedWeights,
          rustAiBridge,
          triRuntimeHybrid: runTriRuntimeHybridPipeline({
            features: featuresVec,
            motionIntensity: safetyStatus?.inSafeZone ? 10 : 32,
            gesturePattern: safetyStatus?.inSafeZone ? 'Statis' : 'Gerak Cepat / Anomali Impuls',
          }),
          probabilisticSegmentation: calibration.latestProbabilisticSeg || calibration.stages?.labelling?.probabilisticSegSummary || null,
          deviceSupport: calibration.deviceSupport || null,
        },
      };
    }

    if (route === 'biometric/supervisor') {
      return biometricManager.registerSupervisor(body.supervisorId, body.pin);
    }

    if (route === 'biometric/enroll') {
      return biometricManager.enrollFace(body.operatorId, body.framesB64);
    }

    if (route === 'biometric/challenge') {
      return biometricManager.issueLivenessChallenge(body.operatorId);
    }

    if (route === 'biometric/verify') {
      const { safetyStatus } = await getCurrentSafetyStatus(locale);
      return biometricManager.verifyFaceAndIssueOverride({
        operatorId: body.operatorId,
        challengeId: body.challengeId,
        framesB64: body.framesB64,
        actionType: body.actionType,
        safetyStatus,
        locale,
      });
    }

    if (route === 'biometric/apd-fallback') {
      const { safetyStatus } = await getCurrentSafetyStatus(locale);
      return biometricManager.verifyApdFallbackAndIssueOverride({
        operatorId: body.operatorId,
        supervisorId: body.supervisorId,
        supervisorPin: body.supervisorPin,
        actionType: body.actionType,
        safetyStatus,
        locale,
      });
    }

    if (route === 'audit/verify') {
      const storeName = body.storeName || 'review_log';
      return storage.readAndVerifyStore(storeName, { actor, logAccess: true });
    }

    if (route === 'taxonomy') {
      const labels = Array.isArray(body?.labels)
        ? body.labels
        : String(body?.labels || '')
            .split(',')
            .map((s) => s.trim())
            .filter(Boolean);
      return summarizeTaxonomyList(labels);
    }

    if (route === 'rl') {
      const action = String(body?.action || 'overview').toLowerCase();
      const seed = Number.parseInt(body?.seed || '42', 10) || 42;
      const algo = String(body?.algo || 'sac').toLowerCase();

      const getBaselineEval = () =>
        evaluatePolicyOnSuite(
          {
            act(state) {
              const distMeters = state[0] * 5.0;
              const gasPpm = state[2] * 100.0;
              if (distMeters <= 0.8 || gasPpm >= 50) return 0;
              if (distMeters <= 2.0) return 0.22;
              return 0.75 * (1 - 0.35 * state[3]);
            },
          },
          { seed: seed + 500 }
        );

      if (action === 'overview') {
        return {
          service: 'HazardBot Industrial RL Training, World-Model, Imitation & Production Ops Infrastructure',
          algorithms: SUPPORTED_RL_ALGORITHMS,
          model: ethicalFilter.llmModel,
          endpoints: {
            health: 'GET /api/health',
            status: 'GET /api/status?locale=id',
            telemetry: 'GET /api/telemetry?locale=id',
            rlOverview: 'GET /api/rl?action=overview',
            rlBenchmark: 'GET /api/rl?action=benchmark&seed=42',
            rlWorldModel: 'GET /api/rl?action=world_model&seed=42',
            rlImitation: 'GET /api/rl?action=imitation&seed=42',
            rlSampleEfficiency: 'GET /api/rl?action=sample_efficiency&budget=45&seed=42',
            rlProductionOps: 'GET /api/rl?action=production_ops&algo=ppo&seed=42',
            rlTrain: 'GET /api/rl?action=train&algo=bootstrapped_sac&seed=42',
            rlRegression: 'GET /api/rl?action=regression&algo=ppo&seed=42',
            rlExportRust: 'GET /api/rl?action=export_rust_data&algo=world_model_mbpo&seed=42',
            rlDeviceSupport: 'GET /api/rl?action=device_support',
            rlProbabilisticSeg: 'GET /api/rl?action=probabilistic_seg&person=18&hand=10&motion=14',
            rlCameraCapture: 'POST /api/rl {"action":"camera_capture",...}',
            taxonomy: 'GET /api/taxonomy?labels=person,ballpoint,apple,cat',
            audit: 'GET /api/audit?storeName=review_log',
            actionReadonly: 'GET /api/action?actionType=query_guidance&commandText=status&locale=id',
          },
        };
      }

      if (action === 'world_model') {
        const trained = trainAndBenchmarkAlgorithm('world_model_mbpo', { seed });
        const baseline = getBaselineEval();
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
        const budget = Number.parseInt(body?.budget || '45', 10) || 45;
        return compareSampleEfficiency({ seed, lowBudgetEpisodes: Math.max(20, Math.min(90, budget)) });
      }

      if (action === 'production_ops') {
        const prodAlgo = String(body?.algo || 'ppo').toLowerCase();
        const telemetryOverrides = Array.isArray(body?.telemetryOverrides)
          ? body.telemetryOverrides
          : null;
        return runProductionOpsReport({ algo: prodAlgo, seed, telemetryOverrides });
      }

      if (action === 'device_support') {
        return probeDeviceSupport(body?.deviceProfile || null);
      }

      if (action === 'probabilistic_seg') {
        return computeProbabilisticSegmentationSummary({
          ratiosPct: body?.ratiosPct || {
            person: Number(body?.person ?? 15),
            hand: Number(body?.hand ?? 8),
            fruit: Number(body?.fruit ?? 0),
            living: Number(body?.living ?? 0),
            object: Number(body?.object ?? 6),
            motion: Number(body?.motion ?? 12),
          },
          motionIntensity: Number(body?.motion ?? 12),
          handCount: Number(body?.hands ?? 1),
        });
      }

      if (action === 'camera_capture') {
        const rawF = Array.isArray(body?.f)
          ? body.f.map(Number)
          : (body?.f ? String(body.f).split(',').map(Number) : [64, 78, 40, 75]);
        const defaultCapture = Array.isArray(body?.captureDataset)
          ? body.captureDataset
          : [{ f: rawF.length === 4 ? rawF : [64, 78, 40, 75], polarity: body?.polarity || 'good' }];
        return ingestRealTimeCameraCapture({
          captureDataset: defaultCapture,
          ratiosPct: body?.ratiosPct || {
            person: Number(body?.person ?? 15),
            hand: Number(body?.hand ?? 8),
            fruit: Number(body?.fruit ?? 0),
            living: Number(body?.living ?? 0),
            object: Number(body?.object ?? 6),
            motion: Number(body?.motion ?? 14),
          },
          motionIntensity: Number(body?.motion ?? 14),
          handCount: Number(body?.hands ?? 1),
          objectCounts: body?.objectCounts || {},
          faceMetrics: body?.faceMetrics || null,
          handMetrics: body?.handMetrics || null,
          gesturePattern: body?.gesturePattern || 'Statis',
          patternTokens: Array.isArray(body?.patternTokens) ? body.patternTokens : null,
          deviceProfile: body?.deviceProfile || null,
          seed,
        });
      }

      if (action === 'tri_runtime_hybrid' || action === 'gpt4_looped_hybrid') {
        const rawF = Array.isArray(body?.f)
          ? body.f.map(Number)
          : (body?.f ? String(body.f).split(',').map(Number) : [66, 84, 60, 82]);
        return runTriRuntimeHybridPipeline({
          features: rawF.length === 4 ? rawF : [66, 84, 60, 82],
          motionIntensity: Number(body?.motion ?? 14),
          faceMetrics: body?.faceMetrics || null,
          handMetrics: body?.handMetrics || null,
          gesturePattern: body?.gesturePattern || 'Statis',
        });
      }

      if (action === 'seg_labelling' || action === 'train_seg_labelling') {
        return runYoloSegRlTrainingPipeline({
          samples: Array.isArray(body?.samples) ? body.samples : [],
          preprocMeta: body?.preprocMeta || null,
          detections: Array.isArray(body?.detections) ? body.detections : [],
          ratiosPct: body?.ratiosPct || { person: 20, hand: 10, object: 8, motion: 15 },
          manualLabels: body?.manualLabels || null,
          epochs: Number(body?.epochs ?? 16) || 16,
          seed,
        });
      }

      if (action === 'deep_pattern' || action === 'deep_object_pattern') {
        return runDeepPatternDetectionPipeline({
          detections: Array.isArray(body?.detections) ? body.detections : [],
          handPresent: Boolean(body?.handPresent ?? true),
          facePresent: Boolean(body?.facePresent ?? true),
          motionIntensity: Number(body?.motion ?? 16),
        });
      }

      if (action === 'pipeline') {
        return runBackgroundTransformerPipeline({
          samples: Array.isArray(body?.samples) ? body.samples : null,
          goodResponses: body?.good !== undefined && body?.good !== null ? Number(body.good) : null,
          badResponses: body?.bad !== undefined && body?.bad !== null ? Number(body.bad) : null,
          deviceProfile: body?.deviceProfile || null,
          seed,
        });
      }

      if (action === 'pretrain') {
        return getBehindTheScenesSummary({ seed, deviceProfile: body?.deviceProfile || null });
      }

      if (action === 'transformer') {
        const rawF = Array.isArray(body?.f)
          ? body.f.map(Number)
          : String(body?.f || '70,82,60,80').split(',').map(Number);
        const features = rawF.length === 4 && rawF.every(Number.isFinite) ? rawF : [70, 82, 60, 80];
        return runLoopedTransformerInference(features, { seed });
      }

      if (action === 'feedback') {
        const rawF = Array.isArray(body?.f)
          ? body.f.map(Number)
          : (body?.f ? String(body.f).split(',').map(Number) : null);
        const features = rawF && rawF.length === 4 && rawF.every(Number.isFinite) ? rawF : null;
        const score = body?.score !== undefined && body?.score !== null ? Number(body.score) : null;
        return recordResponseFeedback({
          polarity: body?.polarity || 'good',
          features,
          score,
          entropy: body?.entropy !== undefined && body?.entropy !== null ? Number(body.entropy) : null,
          deviceProfile: body?.deviceProfile || null,
          seed,
        });
      }

      if (action === 'benchmark') {
        return runStandardizedComparison({ seed });
      }

      if (action === 'train') {
        const trained = trainAndBenchmarkAlgorithm(algo, { seed });
        const baseline = getBaselineEval();
        return {
          ...trained,
          regressionReport: detectPolicyRegression(trained.benchmark, baseline),
        };
      }

      if (action === 'regression') {
        const trained = trainAndBenchmarkAlgorithm(algo, { seed });
        const baseline = getBaselineEval();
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

      if (action === 'voice_qc') {
        return screenVoiceWithQcWorker({
          transcript: String(body?.text || body?.transcript || 'mandheg ojo maju'),
          acoustic: body?.acoustic || {},
          strictEnIdOnly: Boolean(body?.strictEnIdOnly),
        });
      }

      if (action === 'voice_pipeline' || action === 'voice_rl') {
        return runVoiceSixStagePipeline({
          epochs: Number(body?.epochs ?? 28) || 28,
          rlEpisodes: Number(body?.episodes ?? 28) || 28,
          seed,
        });
      }

      if (action === 'humanoid_csv') {
        return {
          ...getHumanoidCsvStats(),
          csvPreview: exportHumanoidTrainingCsv({ limit: 20 }),
          downloadUrl: '/api/humanoid/csv',
        };
      }

      if (action === 'kv_benchmark' || action === 'kv_optimize') {
        return runKvCacheSuiteUnified(body || {});
      }

      if (action === 'slr_search') {
        return searchPublicAndCustomVoiceDatasets({
          query: body?.q || body?.query || '',
          dataset: body?.dataset || 'ALL',
        });
      }

      if (action === 'voice_9stage') {
        return runVoiceNineStagePipeline({
          query: body?.q || body?.query || '',
          dataset: body?.dataset || 'ALL',
          transcript: body?.transcript || body?.text || '',
          acoustic: body?.acoustic || {},
        });
      }

      const err = new Error(`Aksi RL tidak dikenal: ${action}`);
      err.statusCode = 400;
      throw err;
    }

    const err = new Error(`Rute perintah tidak dikenal: ${route}`);
    err.statusCode = 404;
    throw err;
  }

  async function handleGetApiRoute(pathname, searchParams) {
    const locale = searchParams.get('locale') || 'id';

    if (pathname === '/api/health') {
      return {
        status: 200,
        payload: {
          ok: true,
          service: 'HazardBot Industrial Safety Gateway (Rust + Python + Golang AI)',
          pqcSuite: identity.suite,
          fingerprint: identity.fingerprint,
          llmModel: ethicalFilter.llmModel,
          storagePolicy: getStoragePolicyStatus(),
          polyglotServices: {
            rustCoreBound: Boolean(process.env.RUST_CORE_INTERNAL_URL),
            pythonVisionBound: Boolean(process.env.VISION_INTERNAL_URL),
            golangAiBound: Boolean(process.env.GO_AI_INTERNAL_URL),
          },
          kvMethods: ['Ada-KV', 'DMS', 'EchoKV', 'Sim-LLM', 'KVLink'],
        },
      };
    }

    if (pathname === '/api' || pathname === '/api/overview') {
      const payload = await dispatchCommand('rl', { action: 'overview', locale });
      return { status: 200, payload };
    }

    if (pathname === '/api/pqc/identity') {
      return { status: 200, payload: exportPublicBundle(identity) };
    }

    if (pathname === '/api/status') {
      return { status: 200, payload: await dispatchCommand('status', { locale }) };
    }

    if (pathname === '/api/telemetry') {
      return { status: 200, payload: await getCurrentSafetyStatus(locale) };
    }

    if (pathname === '/api/rl') {
      const payload = await dispatchCommand('rl', {
        action: searchParams.get('action') || 'overview',
        algo: searchParams.get('algo') || 'world_model_mbpo',
        seed: searchParams.get('seed') || '42',
        budget: searchParams.get('budget') || '45',
        good: searchParams.get('good'),
        bad: searchParams.get('bad'),
        f: searchParams.get('f'),
        polarity: searchParams.get('polarity'),
        score: searchParams.get('score'),
        person: searchParams.get('person'),
        hand: searchParams.get('hand'),
        fruit: searchParams.get('fruit'),
        living: searchParams.get('living'),
        object: searchParams.get('object'),
        motion: searchParams.get('motion'),
        hands: searchParams.get('hands'),
        text: searchParams.get('text'),
        strict: searchParams.get('strict'),
        rms: searchParams.get('rms'),
        zcr: searchParams.get('zcr'),
        snrDb: searchParams.get('snrDb'),
        epochs: searchParams.get('epochs'),
        episodes: searchParams.get('episodes'),
        locale,
      });
      return { status: 200, payload };
    }

    if (pathname === '/api/taxonomy') {
      const payload = await dispatchCommand('taxonomy', {
        labels: searchParams.get('labels') || '',
        locale,
      });
      return { status: 200, payload };
    }

    if (pathname === '/api/voice/pipeline') {
      return {
        status: 200,
        payload: runVoiceSixStagePipeline({
          epochs: Number(searchParams.get('epochs') ?? 28) || 28,
          rlEpisodes: Number(searchParams.get('episodes') ?? 28) || 28,
          seed: Number(searchParams.get('seed') ?? 42) || 42,
        }),
      };
    }

    if (pathname === '/api/voice/slr-search') {
      return {
        status: 200,
        payload: searchPublicAndCustomVoiceDatasets({
          query: searchParams.get('q') || searchParams.get('query') || '',
          dataset: searchParams.get('dataset') || 'ALL',
        }),
      };
    }

    if (pathname === '/api/voice/9stage') {
      return {
        status: 200,
        payload: runVoiceNineStagePipeline({
          query: searchParams.get('q') || searchParams.get('query') || '',
          dataset: searchParams.get('dataset') || 'ALL',
          transcript: searchParams.get('text') || searchParams.get('transcript') || '',
        }),
      };
    }

    if (pathname === '/api/humanoid/csv') {
      return {
        status: 200,
        payload: {
          ...getHumanoidCsvStats(),
          csvPreview: exportHumanoidTrainingCsv({ limit: 25 }),
        },
      };
    }

    if (pathname === '/api/kv/benchmark' || pathname === '/api/kv/optimize') {
      return {
        status: 200,
        payload: runKvCacheSuiteUnified({
          taskSummary: searchParams.get('taskSummary') || 'hazardbot-kv-get',
        }),
      };
    }

    if (pathname === '/api/audit') {
      const storeName = searchParams.get('storeName') || 'review_log';
      const payload = await dispatchCommand(
        'audit/verify',
        { storeName, locale },
        { actor: 'http-get-audit' }
      );
      return { status: 200, payload };
    }

    if (pathname === '/api/bridge') {
      const action = String(searchParams.get('action') || 'accuracy_benchmark').toLowerCase();
      if (action === 'accuracy_benchmark') {
        return { status: 200, payload: runComprehensiveAccuracyBenchmark() };
      }
      if (action === 'tri_runtime_hybrid' || action === 'gpt4_looped_hybrid') {
        return {
          status: 200,
          payload: runTriRuntimeHybridPipeline({
            motionIntensity: Number(searchParams.get('motion') ?? 14),
          }),
        };
      }
      if (action === 'go_resilience' || action === 'golang_resilience') {
        return {
          status: 200,
          payload: runGoBridge({
            mode: 'resilience_bridge',
            windowTokensUsed: searchParams.has('windowTokensUsed') ? Number(searchParams.get('windowTokensUsed')) : undefined,
            upstreamStatus: searchParams.has('upstreamStatus') ? Number(searchParams.get('upstreamStatus')) : 0,
            forceGc: searchParams.get('forceGc') === 'true',
          }),
        };
      }
      if (action === 'seg_labelling' || action === 'train_seg_labelling') {
        return {
          status: 200,
          payload: runYoloSegRlTrainingPipeline({
            epochs: Number(searchParams.get('epochs') ?? 16) || 16,
            seed: Number(searchParams.get('seed') ?? 42) || 42,
          }),
        };
      }
      if (action === 'deep_pattern' || action === 'deep_object_pattern') {
        return {
          status: 200,
          payload: runDeepPatternDetectionPipeline({
            motionIntensity: Number(searchParams.get('motion') ?? 16),
            handPresent: searchParams.has('hands') ? Number(searchParams.get('hands')) > 0 : true,
          }),
        };
      }
      if (action === 'kv_benchmark' || action === 'kv_optimize') {
        return {
          status: 200,
          payload: runKvCacheSuiteUnified({
            taskSummary: searchParams.get('taskSummary') || 'hazardbot-kv-bridge',
          }),
        };
      }
      return {
        status: 200,
        payload: runRustBridge({
          mode: 'cv_to_scoring',
          cvTelemetry: { motionIntensityPct: 14, meanMotionDiffPct: 1.5, uniqueClassesCount: 3, handPresenceRatioPct: 75 },
        }),
      };
    }

    if (pathname === '/api/action') {
      const actionType = String(searchParams.get('actionType') || 'query_guidance').trim();
      if (!READONLY_GET_ACTIONS.has(actionType)) {
        return {
          status: 403,
          payload: {
            error: 'Aksi kritis dilarang lewat GET; wajib melalui POST /api/pqc/channel atau POST /api/action/evaluate dengan override biometrik.',
          },
        };
      }
      const commandText = searchParams.get('commandText') || 'Pemeriksaan status operasional';
      const payload = await dispatchCommand(
        'action/evaluate',
        { actionType, commandText, locale },
        { actor: 'http-get-action' }
      );
      return { status: 200, payload };
    }

    return null;
  }

  // Handler Web Standard (Request -> Response) untuk Vercel Functions & Node server.
  async function handleWebRequest(request) {
    try {
      const url = new URL(request.url, 'http://localhost');
      const pathname = url.pathname;

      if (request.method === 'GET' && pathname === '/') {
        const html = await fs.readFile(path.join(rootDir, 'public', 'index.html'), 'utf8');
        return new Response(html, {
          status: 200,
          headers: { 'Content-Type': 'text/html; charset=utf-8' },
        });
      }

      if (request.method === 'GET' && (pathname === '/qc-voice-worker.js' || pathname === '/worker/qc-voice-worker.js')) {
        const workerJs = await fs.readFile(path.join(rootDir, 'public', 'qc-voice-worker.js'), 'utf8');
        return new Response(workerJs, {
          status: 200,
          headers: { 'Content-Type': 'application/javascript; charset=utf-8' },
        });
      }

      if (request.method === 'GET' && pathname === '/api/humanoid/csv' && url.searchParams.get('format') !== 'json') {
        const csvText = exportHumanoidTrainingCsv({ limit: 512 });
        return new Response(csvText, {
          status: 200,
          headers: {
            'Content-Type': 'text/csv; charset=utf-8',
            'Content-Disposition': 'attachment; filename="hazardbot_humanoid_training.csv"',
            'Cache-Control': 'no-store',
          },
        });
      }

      if (request.method === 'GET' && pathname.startsWith('/api')) {
        const getResult = await handleGetApiRoute(pathname, url.searchParams);
        if (getResult) {
          return Response.json(getResult.payload, {
            status: getResult.status,
            headers: { 'Cache-Control': 'no-store' },
          });
        }
      }

      if (request.method === 'POST') {
        const raw = await request.text();
        if (Buffer.byteLength(raw, 'utf8') > MAX_BODY_BYTES) {
          return Response.json({ error: 'Ukuran payload melebihi batas maksimal 2 MB.' }, { status: 413 });
        }
        let body = {};
        if (raw.trim()) {
          try {
            body = JSON.parse(raw);
          } catch {
            return Response.json({ error: 'Body JSON tidak valid.' }, { status: 400 });
          }
        }

        if (pathname === '/api/pqc/handshake') {
          const receipt = await channelManager.acceptHandshake(body);
          return Response.json(receipt, { status: 200, headers: { 'Cache-Control': 'no-store' } });
        }

        if (pathname === '/api/pqc/channel') {
          const { payload, clientFingerprint, encryptResponse } = await channelManager.unwrapRequest(body);
          const result = await dispatchCommand(payload.route, payload.body || {}, {
            actor: `pqc-peer:${clientFingerprint.slice(0, 12)}`,
          });
          const encrypted = await encryptResponse({ ok: true, result });
          return Response.json(encrypted, { status: 200, headers: { 'Cache-Control': 'no-store' } });
        }

        if (pathname.startsWith('/api/')) {
          const routeParam = url.searchParams.get('route');
          const route = routeParam || pathname.slice('/api/'.length);
          let extraHeaders = { ...SECURITY_HEADERS };
          if (route === 'action/evaluate' && body?.actionType !== 'emergency_stop') {
            const rlMeta = await enforceRateLimit(request, {
              namespace: 'hazardbot-llm',
              maxRequests: 24,
              windowMs: 60000,
              burstMax: 12,
            });
            extraHeaders = { ...SECURITY_HEADERS, ...buildRateLimitHeaders(rlMeta) };
            if (!rlMeta.allowed) {
              return Response.json(
                { error: `Batas laju pengawasan AI tercapai. Coba lagi dalam ${rlMeta.retryAfterSec} detik.` },
                { status: 429, headers: extraHeaders }
              );
            }
          }
          const result = await dispatchCommand(route, body, { actor: body.operatorId || 'web-console' });
          return Response.json(result, { status: 200, headers: extraHeaders });
        }
      }

      return Response.json({ error: 'Endpoint tidak ditemukan.' }, { status: 404 });
    } catch (error) {
      const status = error?.statusCode || 400;
      return Response.json(
        { error: error?.message || 'Kesalahan server.' },
        { status, headers: { 'Cache-Control': 'no-store' } }
      );
    }
  }

  const server = http.createServer(async (req, res) => {
    try {
      const url = new URL(req.url, `http://${req.headers.host || 'localhost'}`);
      const pathname = url.pathname;

      if (req.method === 'GET' && pathname === '/') {
        const html = await fs.readFile(path.join(rootDir, 'public', 'index.html'), 'utf8');
        res.writeHead(200, { 'Content-Type': 'text/html; charset=utf-8' });
        res.end(html);
        return;
      }

      if (req.method === 'GET' && (pathname === '/qc-voice-worker.js' || pathname === '/worker/qc-voice-worker.js')) {
        const workerJs = await fs.readFile(path.join(rootDir, 'public', 'qc-voice-worker.js'), 'utf8');
        res.writeHead(200, { 'Content-Type': 'application/javascript; charset=utf-8' });
        res.end(workerJs);
        return;
      }

      if (req.method === 'GET' && pathname === '/api/humanoid/csv' && url.searchParams.get('format') !== 'json') {
        const csvText = exportHumanoidTrainingCsv({ limit: 512 });
        res.writeHead(200, {
          'Content-Type': 'text/csv; charset=utf-8',
          'Content-Disposition': 'attachment; filename="hazardbot_humanoid_training.csv"',
          'Cache-Control': 'no-store',
        });
        res.end(csvText);
        return;
      }

      if (req.method === 'GET' && pathname.startsWith('/api')) {
        const getResult = await handleGetApiRoute(pathname, url.searchParams);
        if (getResult) {
          sendJson(res, getResult.status, getResult.payload);
          return;
        }
      }

      if (req.method === 'POST' && pathname === '/api/pqc/handshake') {
        const body = await readJsonBody(req);
        const receipt = await channelManager.acceptHandshake(body);
        sendJson(res, 200, receipt);
        return;
      }

      if (req.method === 'POST' && pathname === '/api/pqc/channel') {
        const frame = await readJsonBody(req);
        const { payload, clientFingerprint, encryptResponse } = await channelManager.unwrapRequest(frame);
        const result = await dispatchCommand(payload.route, payload.body || {}, {
          actor: `pqc-peer:${clientFingerprint.slice(0, 12)}`,
        });
        sendJson(res, 200, await encryptResponse({ ok: true, result }));
        return;
      }

      if (req.method === 'POST' && pathname.startsWith('/api/')) {
        const route = pathname.slice('/api/'.length);
        const body = await readJsonBody(req);
        let extraHeaders = {};
        if (route === 'action/evaluate' && body?.actionType !== 'emergency_stop') {
          const rlMeta = await enforceRateLimit(req, {
            namespace: 'hazardbot-llm',
            maxRequests: 24,
            windowMs: 60000,
            burstMax: 12,
          });
          extraHeaders = buildRateLimitHeaders(rlMeta);
          if (!rlMeta.allowed) {
            sendJson(res, 429, {
              error: `Batas laju pengawasan AI tercapai. Coba lagi dalam ${rlMeta.retryAfterSec} detik.`,
            }, extraHeaders);
            return;
          }
        }
        const result = await dispatchCommand(route, body, { actor: body.operatorId || 'web-console' });
        sendJson(res, 200, result, extraHeaders);
        return;
      }

      sendJson(res, 404, { error: 'Endpoint tidak ditemukan.' });
    } catch (error) {
      const status = error?.statusCode || 400;
      sendJson(res, status, { error: error?.message || 'Kesalahan server.' });
    }
  });

  async function close() {
    await pythonBridge.stop();
    if (server.listening) {
      await new Promise((resolve) => server.close(resolve));
    }
  }

  return {
    server,
    identity,
    storage,
    stateStore,
    culturalManager,
    pythonBridge,
    ethicalFilter,
    biometricManager,
    dispatchCommand,
    handleWebRequest,
    close,
  };
}

if (process.argv[1] && path.resolve(process.argv[1]) === __filename) {
  const port = Number(process.env.PORT || 3100);
  const ctx = await createHazardBotContext();
  ctx.server.listen(port, '127.0.0.1', () => {
    console.log(`HazardBot server aktif di http://127.0.0.1:${port}`);
    console.log(`PQC Suite: ${ctx.identity.suite}`);
    console.log(`Fingerprint: ${ctx.identity.fingerprint}`);
  });
}
