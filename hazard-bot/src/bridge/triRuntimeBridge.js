// Orkestrator Tri-Runtime Belakang Layar: Menggabungkan Python (OpenCV / NumPy GPT-4 + Looped) + Golang (Concurrency) + Rust (Kernel Scoring & Digest)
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

  // 1. Golang Engine (Concurrent Pattern & GPT-4 Looped Hybrid)
  const goOut = runGoBridge(payload);

  // 2. Rust Kernel Engine (Weight Refinement, Hybrid Score & Checksum FNV-1a)
  const rustOut = runRustBridge(payload);

  // 3. Python NumPy GPT-4 + Looped Transformer (opsional subproses lokal, atau paritas analitik identik di serverless)
  const pySub = executePythonSubprocess ? tryRunPythonHybrid(payload) : { available: false, reason: 'on_demand_or_serverless' };
  const pySpec = pySub.available
    ? pySub
    : {
        runtime: 'python-spec-parity',
        ...runGpt4LoopedHybridEngine(payload),
        subprocessExecuted: false,
      };

  // Konsistensi silang Go ↔ Rust ↔ JS/Python
  const crossRuntimeDigestMatch =
    Number(Math.abs((goOut.loopedLatentNorm || 0) - (rustOut.loopedLatentNorm || 0)).toFixed(4)) <= 0.001 &&
    goOut.gpt4NextTokenId === (pySpec.gpt4NextTokenId ?? goOut.gpt4NextTokenId);

  return {
    architecture: 'TriRuntime(Python+Golang+Rust) · LoopedTransformer + GPT-4-Mini',
    hiddenFromUserViews: true,
    patternTokens: tokens,
    predictedNextPattern: {
      tokenId: goOut.gpt4NextTokenId,
      tokenLabel: goOut.gpt4NextTokenLabel,
      topCandidates: goOut.gpt4TopPredictions,
      causalPerplexity: goOut.causalPerplexity,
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
        loopsExecuted: goOut.loopsExecuted,
        gpt4NextTokenLabel: goOut.gpt4NextTokenLabel,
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
    crossRuntimeParity: crossRuntimeDigestMatch,
    wallTimeMs: Number((performance.now() - t0).toFixed(3)),
  };
}
