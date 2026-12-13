// Orkestrator Tri-Runtime Belakang Layar:
//   - Python (OpenCV Farneback + NumPy Looped Transformer Mini & GPT-4 Mini)
//   - Rust (Kernel Scoring, Checksum FNV-1a, Verifikasi Paritas Looped+GPT-4)
//   - Golang (Khusus Latency, Retensi, Fallback, Garbage Collector Degradasi Token AI & Bridge Antar Data)
import { execFileSync } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { encodeMultimodalTelemetryToTokens, runGpt4LoopedHybridEngine } from '../ml/gpt4LoopedHybrid.js';
import { runGoBridge } from './goBridge.js';
import { runRustBridge } from './rustBridge.js';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const ROOT_DIR = path.resolve(__dirname, '../..');
const PY_ENGINE_PATH = path.join(ROOT_DIR, 'python', 'gpt4_looped_engine.py');

function tryRunPythonHybrid(payload, { timeoutMs = 2500 } = {}) {
  if (!fs.existsSync(PY_ENGINE_PATH)) {
    return { available: false, reason: 'python_script_missing' };
  }
  const pyExec = process.env.VERCEL ? null : (process.platform === 'win32' ? 'python' : 'python3');
  if (!pyExec) {
    return { available: false, reason: 'serverless_python_skipped' };
  }
  try {
    const raw = execFileSync(pyExec, [PY_ENGINE_PATH, '-'], {
      input: JSON.stringify(payload),
      encoding: 'utf8',
      timeout: timeoutMs,
    });
    const parsed = JSON.parse(raw.trim());
    return { available: true, ...parsed };
  } catch (err) {
    return { available: false, reason: err?.message || 'python_exec_unavailable' };
  }
}

export function runTriRuntimeHybridPipeline({
  features = [64, 82, 60, 78],
  motionIntensity = 14,
  faceMetrics = null,
  handMetrics = null,
  objectCounts = {},
  gesturePattern = 'Statis',
  patternTokens = null,
  maxLoops = 3,
  pythonFlow = null,
  classes = [],
  rawPayloadChars = 0,
  upstreamStatus = 0,
  forceGc = false,
  executePythonSubprocess = false,
} = {}) {
  const t0 = performance.now();
  const tokens =
    Array.isArray(patternTokens) && patternTokens.length > 0
      ? patternTokens
      : encodeMultimodalTelemetryToTokens({
          motionIntensity,
          faceMetrics,
          handMetrics,
          objectCounts,
          gesturePattern,
        });

  const payload = {
    mode: 'gpt4_looped_hybrid',
    features,
    patternTokens: tokens,
    maxLoops,
    pythonFlow: pythonFlow || {
      activity: features[0],
      smoothness: features[1],
    },
  };

  // 1. Python NumPy GPT-4 Mini + Looped Transformer (subproses lokal bila diminta, atau paritas analitik identik di serverless)
  const pySub = executePythonSubprocess ? tryRunPythonHybrid(payload) : { available: false, reason: 'on_demand_or_serverless' };
  const pySpec = pySub.available
    ? pySub
    : {
        runtime: 'python-spec-parity',
        ...runGpt4LoopedHybridEngine(payload),
        subprocessExecuted: false,
      };

  // 2. Rust Kernel Engine (Weight Refinement, Hybrid Score & Checksum FNV-1a)
  const rustOut = runRustBridge(payload);

  // 3. Golang Resilience & Inter-Data Bridge (Khusus Latency, Retensi, Fallback, GC Degradasi Token AI & Bridge Antar Data)
  const goOut = runGoBridge({
    mode: 'resilience_bridge',
    features,
    pythonFlow: payload.pythonFlow,
    rustScores: { verifiedScore: rustOut.verifiedHybridScore },
    verifiedScore: rustOut.verifiedHybridScore,
    rustDigest: rustOut.bridgeDigest,
    gpt4NextPattern: pySpec.gpt4NextTokenLabel,
    classes,
    rawPayloadChars,
    upstreamStatus,
    forceGc,
    gesturePattern,
    faceExpression: faceMetrics?.expression || 'Netral / Tidak Terdeteksi',
    handPosture: handMetrics?.posture || 'Tidak Aktif',
  });

  // Konsistensi silang Python <-> Rust (Looped + GPT-4 Mini) & validasi Inter-Data Bridge Golang
  const crossRuntimeParity =
    Math.abs((pySpec.loopedLatentNorm || 0) - (rustOut.loopedLatentNorm || 0)) <= 0.001 &&
    pySpec.gpt4NextTokenId === (rustOut.gpt4NextTokenId ?? pySpec.gpt4NextTokenId) &&
    goOut.interDataBridge?.bridgeVerified === true;

  return {
    architecture:
      'TriRuntime(Python[Looped+GPT4]+Rust[Kernel]+Golang[Latency,Retention,GC,Fallback,InterDataBridge])',
    hiddenFromUserViews: true,
    patternTokens: tokens,
    predictedNextPattern: {
      tokenId: pySpec.gpt4NextTokenId,
      tokenLabel: pySpec.gpt4NextTokenLabel,
      topCandidates: pySpec.gpt4TopPredictions,
      causalPerplexity: pySpec.causalPerplexity,
    },
    loopedTransformerState: {
      loopsExecuted: rustOut.loopsExecuted,
      earlyExited: rustOut.loopedEarlyExited,
      latentNorm: rustOut.loopedLatentNorm,
      refinedWeights: rustOut.refinedWeights,
      verifiedHybridScore: rustOut.verifiedHybridScore,
    },
    runtimes: {
      golang: {
        executionEngine: goOut.executionEngine,
        role: goOut.role,
        bridgeLatencyMs: goOut.latency.bridgeLatencyMs,
        recommendedTimeoutMs: goOut.latency.recommendedTimeoutMs,
        retentionWindowSec: goOut.retention.retentionWindowSec,
        retainedAfterGc: goOut.retention.retainedAfterGc,
        gcTriggered: goOut.garbageCollector.gcTriggered,
        evictedEntries: goOut.garbageCollector.evictedEntries,
        tokenDegradationTier: goOut.tokenDegradation.tier,
        fallbackActive: goOut.fallback.active,
        interBridgeDigest: goOut.interDataBridge.interBridgeDigest,
        bridgedScore: goOut.interDataBridge.bridgedScore,
      },
      rust: {
        executionEngine: rustOut.executionEngine,
        bridgeDigest: rustOut.bridgeDigest,
        verifiedHybridScore: rustOut.verifiedHybridScore,
      },
      python: {
        runtime: pySpec.runtime,
        subprocessExecuted: Boolean(pySub.available),
        gpt4NextTokenLabel: pySpec.gpt4NextTokenLabel,
        causalPerplexity: pySpec.causalPerplexity,
      },
    },
    golangResilience: goOut,
    crossRuntimeParity,
    wallTimeMs: Number((performance.now() - t0).toFixed(3)),
  };
}
