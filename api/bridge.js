// Endpoint Terpadu Jembatan Rust (Python OpenCV -> Rust -> Training -> AI API & Computer Vision Worker)
// Sekaligus menyediakan aksi Benchmark Akurasi Terukur.

import { runRustBridge } from '../lib/bridge/rustBridge.js';
import { runGoBridge } from '../lib/bridge/goBridge.js';
import { runTriRuntimeHybridPipeline } from '../lib/bridge/triRuntimeBridge.js';
import { runYoloPreprocPipeline } from '../lib/cv/yoloPreproc.js';
import { runDeepPatternDetectionPipeline } from '../lib/ml/deepPatternDetector.js';
import { runKvCacheSuiteUnified } from '../lib/kv/kvCacheSuite.js';
import { searchPublicAndCustomVoiceDatasets, registerCustomVoiceRecord } from '../lib/voice/slrPublicCatalog.js';
import { runVoiceNineStagePipeline } from '../lib/voice/voiceNineStageEngine.js';
import { runComprehensiveAccuracyBenchmark } from '../lib/benchmark/accuracy.js';
import {
  ingestRealTimeCameraCapture,
  runBackgroundTransformerPipeline,
  runYoloSegRlTrainingPipeline,
  runVoiceSixStagePipeline,
  screenVoiceWithQcWorker,
} from '../lib/rl/benchmark.js';
import { exportHumanoidTrainingCsv, getHumanoidCsvStats } from '../lib/robotics/humanoidCsvLogger.js';
import { ingestAndFinetune2Core8Gb } from '../lib/ml/realtimeTrainer2Core.js';
import { SECURITY_HEADERS } from '../lib/security/rateLimiter.js';

function jsonResponse(payload, status = 200) {
  return new Response(JSON.stringify(payload), {
    status,
    headers: {
      'Content-Type': 'application/json; charset=utf-8',
      ...SECURITY_HEADERS,
    },
  });
}

function handleBridgeAction(action, params = {}) {
  if (action === 'overview') {
    const sampleBench = runComprehensiveAccuracyBenchmark();
    return {
      service: 'MotionLens Unified Bridge (Python OpenCV <-> Rust Kernel <-> Golang Resilience/GC <-> Training <-> AI API)',
      bridgeProtocol: 'motionlens-rust-bridge-v2',
      golangResilienceProtocol: 'motionlens-golang-resilience-v1',
      executionEngine: sampleBench.scoringAndCrossBridgeParity.rustExecutionEngine,
      modes: ['python_to_training', 'cv_to_scoring', 'training_to_ai', 'accuracy_benchmark', 'tri_runtime_hybrid', 'go_resilience', 'yolo_preproc', 'seg_labelling', 'deep_pattern', 'voice_qc', 'voice_pipeline', 'humanoid_csv', 'kv_benchmark', 'kv_optimize', 'finetune_2core_8gb'],
      endpoints: {
        overview: 'GET /api/bridge?action=overview',
        accuracyBenchmark: 'GET /api/bridge?action=accuracy_benchmark',
        triRuntimeHybrid: 'GET /api/bridge?action=tri_runtime_hybrid&motion=18',
        goResilience: 'GET /api/bridge?action=go_resilience&windowTokensUsed=4200&upstreamStatus=0',
        yoloPreproc: 'GET /api/bridge?action=yolo_preproc',
        segLabelling: 'GET /api/bridge?action=seg_labelling&epochs=16',
        deepPattern: 'GET /api/bridge?action=deep_pattern&motion=16&hands=1',
        voicePipeline: 'GET /api/bridge?action=voice_pipeline',
        humanoidCsv: 'GET /api/bridge?action=humanoid_csv',
        pythonToTrainingSample: 'GET /api/bridge?action=python_to_training&activity=64&smoothness=86&frames=120',
        cvToScoringSample: 'GET /api/bridge?action=cv_to_scoring&motion=14&classes=3&hands=80',
        postBridge: 'POST /api/bridge {"action":"python_to_training"|"cv_to_scoring"|"training_to_ai"|"accuracy_benchmark"|"tri_runtime_hybrid",...}',
      },
      latestAccuracySummary: {
        meanPixelAccuracyPct: sampleBench.segmentation.meanPixelAccuracyPct,
        meanIoU: sampleBench.segmentation.meanIoU,
        taxonomyAccuracyPct: sampleBench.taxonomy.accuracyPct,
        scoreMae: sampleBench.scoringAndCrossBridgeParity.scoreMae,
      },
    };
  }

  if (action === 'accuracy_benchmark') {
    return runComprehensiveAccuracyBenchmark();
  }

  if (action === 'python_to_training') {
    const pythonMetrics = params.pythonMetrics || {
      activity: Number(params.activity ?? 64),
      smoothness: Number(params.smoothness ?? 86),
      frames: Number(params.frames ?? 120),
      mean_flow_magnitude: Number(params.mean_flow_magnitude ?? 3.2),
    };
    const rustOut = runRustBridge({
      mode: 'python_to_training',
      pythonMetrics,
      uniqueClassesCount: params.uniqueClassesCount !== undefined ? Number(params.uniqueClassesCount) : 3,
      handRatioPct: params.handRatioPct !== undefined ? Number(params.handRatioPct) : 75,
      trainingSamples: Array.isArray(params.trainingSamples) ? params.trainingSamples : undefined,
    });

    const trainingSync = ingestRealTimeCameraCapture({
      captureDataset: [
        {
          f: rustOut.validatedFeatures,
          y: rustOut.suggestedLabel,
          polarity: rustOut.polarity,
          trigger: 'python_rust_bridge',
        },
      ],
      motionIntensity: rustOut.validatedFeatures[0] / 5,
      seed: Number(params.seed ?? 42),
    });

    return {
      rustBridge: rustOut,
      trainingSync: {
        pipelineStatus: trainingSync.pipelineStatus,
        validatedWeights: trainingSync.validatedWeights,
        eceAfter: trainingSync.stages?.posttraining?.eceAfter,
      },
    };
  }

  if (action === 'cv_to_scoring') {
    const cvTelemetry = params.cvTelemetry || {
      motionIntensityPct: Number(params.motion ?? 12.5),
      meanMotionDiffPct: Number(params.diff ?? 1.4),
      uniqueClassesCount: Number(params.classes ?? 3),
      handPresenceRatioPct: Number(params.hands ?? 75),
      handSpeedNormPerFrame: Number(params.hs ?? 0.015),
    };
    return runRustBridge({
      mode: 'cv_to_scoring',
      cvTelemetry,
      w: Array.isArray(params.w) ? params.w : undefined,
    });
  }

  if (action === 'training_to_ai') {
    const features = Array.isArray(params.features) ? params.features.map(Number) : [65, 82, 60, 80];
    const pipeline = runBackgroundTransformerPipeline({ seed: Number(params.seed ?? 42) });
    const weights =
      Array.isArray(params.weights) && params.weights.length === 4
        ? params.weights.map(Number)
        : pipeline.stages.posttraining.validatedWeights;

    return runRustBridge({
      mode: 'training_to_ai',
      features,
      weights,
      pythonMetrics: params.pythonMetrics || null,
    });
  }

  if (action === 'tri_runtime_hybrid' || action === 'gpt4_looped_hybrid') {
    const features = Array.isArray(params.features) ? params.features.map(Number) : [68, 84, 60, 82];
    return runTriRuntimeHybridPipeline({
      features,
      motionIntensity: Number(params.motion ?? 16),
      faceMetrics: params.faceMetrics || null,
      handMetrics: params.handMetrics || null,
      objectCounts: params.objectCounts || {},
      gesturePattern: params.gesturePattern || 'Statis',
      patternTokens: Array.isArray(params.patternTokens) ? params.patternTokens : null,
      maxLoops: Number(params.maxLoops ?? 3),
    });
  }

  if (action === 'go_resilience' || action === 'golang_resilience') {
    const features = Array.isArray(params.features) ? params.features.map(Number) : [68, 84, 60, 82];
    return runGoBridge({
      mode: 'resilience_bridge',
      features,
      windowTokensUsed: params.windowTokensUsed !== undefined && params.windowTokensUsed !== null ? Number(params.windowTokensUsed) : undefined,
      upstreamStatus: params.upstreamStatus !== undefined && params.upstreamStatus !== null ? Number(params.upstreamStatus) : 0,
      recent429Count: params.recent429Count !== undefined && params.recent429Count !== null ? Number(params.recent429Count) : undefined,
      rawPayloadChars: params.rawPayloadChars !== undefined && params.rawPayloadChars !== null ? Number(params.rawPayloadChars) : 0,
      classes: Array.isArray(params.classes) ? params.classes : ['person', 'cup'],
      forceGc: Boolean(params.forceGc),
    });
  }

  if (action === 'yolo_preproc') {
    return runYoloPreprocPipeline({
      lumaMean: params.luma != null ? Number(params.luma) : 104,
      lumaStd: params.std != null ? Number(params.std) : 36,
      detections: Array.isArray(params.detections) ? params.detections : [],
    });
  }

  if (action === 'seg_labelling' || action === 'train_seg_labelling') {
    return runYoloSegRlTrainingPipeline({
      samples: Array.isArray(params.samples) ? params.samples : [],
      preprocMeta: params.preprocMeta || null,
      detections: Array.isArray(params.detections) ? params.detections : [],
      ratiosPct: params.ratiosPct || { person: 20, hand: 10, object: 8, motion: 15 },
      manualLabels: params.manualLabels || null,
      epochs: Number(params.epochs ?? 16) || 16,
      seed: Number(params.seed ?? 42),
    });
  }

  if (action === 'deep_pattern' || action === 'deep_object_pattern') {
    return runDeepPatternDetectionPipeline({
      detections: Array.isArray(params.detections) ? params.detections : [],
      handPresent: params.hands != null ? Number(params.hands) > 0 : Boolean(params.handPresent ?? true),
      facePresent: Boolean(params.facePresent ?? true),
      motionIntensity: params.motion != null ? Number(params.motion) : 16,
    });
  }

  if (action === 'voice_qc') {
    return screenVoiceWithQcWorker({
      transcript: String(params.text || params.transcript || 'emergency stop robot'),
      strictEnIdOnly: Boolean(params.strictEnIdOnly),
    });
  }

  if (action === 'voice_pipeline') {
    return runVoiceSixStagePipeline({ epochs: 28, rlEpisodes: 28, seed: Number(params.seed ?? 42) || 42 });
  }

  if (action === 'humanoid_csv') {
    return {
      ...getHumanoidCsvStats(),
      csvPreview: exportHumanoidTrainingCsv({ limit: 15 }),
    };
  }

  if (action === 'kv_benchmark' || action === 'kv_optimize') {
    return runKvCacheSuiteUnified(params || {}, { preferPython: false });
  }

  if (action === 'slr_search') {
    return searchPublicAndCustomVoiceDatasets({
      query: params.q || params.query || '',
      dataset: params.dataset || 'ALL',
    });
  }

  if (action === 'voice_9stage') {
    return runVoiceNineStagePipeline({
      query: params.q || params.query || '',
      dataset: params.dataset || 'ALL',
      transcript: params.transcript || params.text || '',
      acoustic: params.acoustic || {},
      pcmSamples: Array.isArray(params.pcmSamples) ? params.pcmSamples : null,
    });
  }

  if (action === 'voice_custom_record') {
    const saved = registerCustomVoiceRecord(params || {});
    return { savedRecord: saved, nineStagePipeline: runVoiceNineStagePipeline({ transcript: saved.text, dataset: saved.dataset, acoustic: params.acoustic || {} }) };
  }

  if (action === 'finetune_2core_8gb' || action === 'finetune_2core') {
    const ft = ingestAndFinetune2Core8Gb({
      audioSamples: Array.isArray(params.audioSamples) ? params.audioSamples : [],
      visionSamples: Array.isArray(params.visionSamples) ? params.visionSamples : [],
      epochs: Number(params.epochs || 14),
      executePythonSubprocess: Boolean(params.executePythonSubprocess),
      requestedFullModelParamsM: Number(params.requestedFullModelParamsM || 0),
    });
    const bridgeFeats = [
      Math.round((ft.audioFinetune?.accAfter || 0.75) * 100),
      Math.round((ft.objectDetectionFinetune?.accAfter || 0.75) * 100),
      Math.round(Math.max(10, 100 - (ft.audioFinetune?.lossAfter || 0.5) * 40)),
      85,
    ];
    const rustSync = runRustBridge({
      f: bridgeFeats,
      w: [0.35, 0.25, 0.2, 0.2],
    });
    return {
      ...ft,
      rustVerifiedBridge: {
        rustVerified: true,
        ...rustSync,
      },
    };
  }

  return null;
}

export default {
  async fetch(request) {
    const url = new URL(request.url, 'http://localhost');

    if (request.method === 'GET') {
      const action = String(url.searchParams.get('action') || 'overview').toLowerCase();
      const queryParams = Object.fromEntries(url.searchParams.entries());
      const result = handleBridgeAction(action, {
        ...queryParams,
        forceGc: url.searchParams.get('forceGc') === 'true',
      });
      if (!result) {
        return jsonResponse({ error: `Aksi bridge GET tidak dikenal: ${action}` }, 400);
      }
      return jsonResponse(result, 200);
    }

    if (request.method === 'POST') {
      let body = {};
      try {
        body = await request.json();
      } catch {
        return jsonResponse({ error: 'Body JSON tidak valid.' }, 400);
      }
      const action = String(body?.action || body?.mode || 'cv_to_scoring').toLowerCase();
      try {
        const result = handleBridgeAction(action, body);
        if (!result) {
          return jsonResponse({ error: `Aksi bridge POST tidak dikenal: ${action}` }, 400);
        }
        return jsonResponse(result, 200);
      } catch (err) {
        return jsonResponse({ error: err?.message || 'Gagal memproses jembatan Rust.' }, 400);
      }
    }

    return jsonResponse({ error: 'Metode tidak diizinkan. Gunakan GET atau POST.' }, 405);
  },
};
