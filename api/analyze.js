// Endpoint Vercel untuk analisis metrik gerak dan klasifikasi taksonomi objek melalui Groq API.
// Mendukung GET (informasi endpoint, taksonomi, & kueri ringkas) serta POST (analisis lengkap dengan reasoning & function calling).

import { summarizeTaxonomyList } from '../lib/taxonomy.js';
import {
  trainAndBenchmarkAlgorithm,
  recordResponseFeedback,
  runLoopedTransformerInference,
  getBehindTheScenesSummary,
} from '../lib/rl/benchmark.js';
import { computeProbabilisticSegmentationSummary } from '../lib/ml/probabilisticSeg.js';
import { runRustBridge } from '../lib/bridge/rustBridge.js';
import { runTriRuntimeHybridPipeline } from '../lib/bridge/triRuntimeBridge.js';
import {
  SECURITY_HEADERS,
  buildRateLimitHeaders,
  enforceRateLimit,
  redactSecrets,
} from '../lib/security/rateLimiter.js';

const GROQ_ENDPOINT = 'https://api.groq.com/openai/v1/chat/completions';
const DEFAULT_GROQ_MODEL = 'qwen/qwen3.8-27b';
const MAX_REQUEST_BYTES = 32768;
const MAX_USER_CONTENT_CHARS = 6000;
const REQUEST_TIMEOUT_MS = 25000;

const SYSTEM_PROMPT =
  'Kamu analis gerak video & visi komputer. Dari metrik JSON (aktivitas, kehalusan, variasi objek, aktivitas tangan, skor, daftar kelas, satuan kecepatan, dan jembatan Rust), gunakan tool bila perlu untuk memeriksa taksonomi benda (person/human, buah, benda hidup vs benda mati), jembatan Rust, dan kebijakan kalibrasi adaptif, lalu beri ringkasan, kekuatan, kelemahan, dan 3 saran perbaikan dalam Bahasa Indonesia, singkat.';

const GROQ_TOOLS = [
  {
    type: 'function',
    function: {
      name: 'classify_object_taxonomy',
      description:
        'Mengklasifikasikan daftar label objek menjadi person/human, buah, makhluk hidup lain, atau benda non-person, serta status benda hidup vs benda mati.',
      parameters: {
        type: 'object',
        properties: {
          labels: {
            type: 'array',
            items: { type: 'string' },
            description: 'Daftar nama kelas objek yang terdeteksi.',
          },
        },
        required: ['labels'],
      },
    },
  },
  {
    type: 'function',
    function: {
      name: 'get_adaptive_calibration_policy',
      description:
        'Mengambil metrik kebijakan kalibrasi adaptif (Reinforcement Learning / RL di belakang layar: PPO, SAC, TD-MPC, World-Model MBPO, BC, IQL, GAIL, Bootstrapped-SAC).',
      parameters: {
        type: 'object',
        properties: {
          algorithm: {
            type: 'string',
            enum: ['ppo', 'sac', 'td_mpc', 'world_model_mbpo', 'bc', 'iql', 'gail', 'bootstrapped_sac'],
            description: 'Nama algoritma kalibrasi/imitation yang dievaluasi.',
          },
        },
        required: ['algorithm'],
      },
    },
  },
  {
    type: 'function',
    function: {
      name: 'evaluate_rust_bridge',
      description:
        'Menjalankan jembatan Rust (training_to_ai / cv_to_scoring) untuk memvalidasi skor berbobot, checksum FNV-1a, dan paritas Python/CV/Training.',
      parameters: {
        type: 'object',
        properties: {
          features: {
            type: 'array',
            items: { type: 'number' },
          },
          weights: {
            type: 'array',
            items: { type: 'number' },
          },
        },
        required: ['features', 'weights'],
      },
    },
  },
  {
    type: 'function',
    function: {
      name: 'get_probabilistic_seg_and_calibration',
      description:
        'Mengambil posterior segmentasi probabilistik (Softmax + entropi Shannon) serta status pre-train, train, post-train Looped Transformer Mini.',
      parameters: {
        type: 'object',
        properties: {
          motionIntensity: { type: 'number' },
          handCount: { type: 'number' },
          ratiosPct: { type: 'object' },
        },
      },
    },
  },
];

function createJsonResponse(payload, status = 200, extraHeaders = {}) {
  return Response.json(payload, {
    status,
    headers: {
      ...SECURITY_HEADERS,
      ...extraHeaders,
    },
  });
}

function isValidMetricsBody(body) {
  if (!body || typeof body !== 'object' || Array.isArray(body)) {
    return false;
  }
  return Object.keys(body).length > 0;
}

function executeToolCall(name, rawArgs) {
  let args = {};
  try {
    args = rawArgs ? JSON.parse(rawArgs) : {};
  } catch {
    args = {};
  }

  if (name === 'classify_object_taxonomy') {
    const labels = Array.isArray(args.labels) ? args.labels.slice(0, 20) : [];
    const tax = summarizeTaxonomyList(labels);
    return {
      counts: tax.counts,
      groups: tax.groups,
    };
  }

  if (name === 'get_adaptive_calibration_policy' || name === 'get_rl_policy_summary') {
    const algo = args.algorithm || 'sac';
    const result = trainAndBenchmarkAlgorithm(algo, { seed: 42 });
    return {
      algorithm: result.algorithm,
      calibrationExplanation: 'Reinforcement Learning (RL): kalibrasi kebijakan adaptif di belakang layar.',
      meanBenchmarkReturn: result.benchmark.meanBenchmarkReturn,
      safetyComplianceRate: result.benchmark.fieldMetrics?.safetyComplianceRate ?? null,
      latencyMs: Number((result.wallTimeMs || 0).toFixed(2)),
    };
  }

  if (name === 'evaluate_rust_bridge' || name === 'evaluate_rust_training_readiness') {
    const f = Array.isArray(args.features) && args.features.length === 4 ? args.features.map(Number) : [50, 50, 40, 50];
    const w = Array.isArray(args.weights) && args.weights.length === 4 ? args.weights.map(Number) : [0.35, 0.25, 0.2, 0.2];
    const bridged = runRustBridge({ mode: 'training_to_ai', features: f, weights: w });
    const triHybrid = runTriRuntimeHybridPipeline({ features: f, maxLoops: 3 });
    return {
      rustReady: true,
      executionEngine: bridged.executionEngine,
      verifiedScore: bridged.verifiedScore,
      weightedScore: bridged.verifiedScore,
      bridgeDigest: bridged.bridgeDigest,
      gpt4NextPattern: triHybrid.predictedNextPattern.tokenLabel,
      crossRuntimeParity: triHybrid.crossRuntimeParity,
    };
  }

  if (name === 'get_probabilistic_seg_and_calibration') {
    const probSeg = computeProbabilisticSegmentationSummary({
      ratiosPct: args.ratiosPct || {},
      motionIntensity: Number(args.motionIntensity ?? 0),
      handCount: Number(args.handCount ?? 0),
    });
    const bgSummary = getBehindTheScenesSummary({ seed: 42 });
    return {
      normalizedEntropy: probSeg.normalizedEntropy,
      confidenceMargin: probSeg.confidenceMargin,
      calibrationStatus: bgSummary.status,
      validatedWeights: bgSummary.validatedWeights,
      deviceTier: bgSummary.deviceSupport?.deviceTier,
      eceAfter: bgSummary.posttraining?.eceAfter,
    };
  }

  return { error: `Tool tidak dikenal: ${name}` };
}

async function runGroqAnalysis(metricsBody) {
  const apiKey = (process.env.GROQ_API_KEY || '').replace(/^\uFEFF/, '').trim();
  if (!apiKey) {
    return {
      status: 500,
      payload: {
        error:
          'GROQ_API_KEY belum diatur di environment variable Vercel. Tambahkan key tersebut di pengaturan proyek lalu deploy ulang.',
      },
    };
  }

  const model = (process.env.GROQ_MODEL || '').replace(/^\uFEFF/, '').trim() || DEFAULT_GROQ_MODEL;
  const taxonomy = summarizeTaxonomyList(Array.isArray(metricsBody.kelas) ? metricsBody.kelas : []);
  const initialFeatureVec = metricsBody.fitur
    ? [
        Number(metricsBody.fitur.aktivitas ?? 50),
        Number(metricsBody.fitur.kehalusan ?? 50),
        Number(metricsBody.fitur.variasi_objek ?? 40),
        Number(metricsBody.fitur.aktivitas_tangan ?? 50),
      ]
    : [Number(metricsBody.skor ?? 50), 75, Math.min(100, (metricsBody.kelas?.length || 1) * 20), 50];
  const rustPreAiBridge = runRustBridge({
    mode: 'training_to_ai',
    features: initialFeatureVec,
    weights: Array.isArray(metricsBody.bobot) ? metricsBody.bobot : undefined,
    pythonMetrics: metricsBody.pythonMetrics || null,
  });
  const triRuntimeHybrid = runTriRuntimeHybridPipeline({
    features: initialFeatureVec,
    motionIntensity: Number(metricsBody.fitur?.aktivitas ?? 0) / 5,
    faceMetrics: metricsBody.wajah || metricsBody.faceMetrics || null,
    handMetrics: metricsBody.tangan_detail || metricsBody.handMetrics || null,
    objectCounts: taxonomy.counts || {},
    gesturePattern: metricsBody.pola_gerakan || metricsBody.gesturePattern || 'Statis',
  });
  const enrichedBody = {
    ...metricsBody,
    rustBridgeVerifiedScore: rustPreAiBridge.verifiedScore,
    rustBridgeDigest: rustPreAiBridge.bridgeDigest,
    gpt4LoopedNextPattern: triRuntimeHybrid.predictedNextPattern.tokenLabel,
  };
  const serializedMetrics = JSON.stringify(enrichedBody).slice(0, MAX_USER_CONTENT_CHARS);

  const messages = [
    { role: 'system', content: SYSTEM_PROMPT },
    { role: 'user', content: serializedMetrics },
  ];

  const executedToolCalls = [];
  const reasoningChunks = [];
  let finalMessage = null;

  try {
    for (let round = 0; round < 3; round += 1) {
      const requestBody = {
        model,
        temperature: 0.3,
        max_completion_tokens: 1800,
        messages,
        tools: GROQ_TOOLS,
        tool_choice: round === 0 ? 'auto' : 'none',
      };

      // Aktifkan reasoning terstruktur ('low' agar ringkas namun cukup menyisakan token untuk jawaban akhir)
      if (model.includes('qwen') || model.includes('gpt-oss')) {
        requestBody.reasoning_effort = round >= 2 ? 'none' : 'low';
        requestBody.reasoning_format = 'parsed';
      }

      let groqResponse = await fetch(GROQ_ENDPOINT, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          Authorization: `Bearer ${apiKey}`,
        },
        body: JSON.stringify(requestBody),
        signal: AbortSignal.timeout(REQUEST_TIMEOUT_MS),
      });

      if (groqResponse.status === 429) {
        const retryAfterSec = Number(groqResponse.headers.get('retry-after')) || 2;
        if (retryAfterSec <= 3) {
          await new Promise((r) => setTimeout(r, Math.max(800, retryAfterSec * 1000)));
          groqResponse = await fetch(GROQ_ENDPOINT, {
            method: 'POST',
            headers: {
              'Content-Type': 'application/json',
              Authorization: `Bearer ${apiKey}`,
            },
            body: JSON.stringify(requestBody),
            signal: AbortSignal.timeout(REQUEST_TIMEOUT_MS),
          });
        }
      }

      if (!groqResponse.ok) {
        const errorPayload = await groqResponse.json().catch(() => null);
        const upstreamMessage = errorPayload?.error?.message;
        const status = groqResponse.status === 429 ? 429 : 502;
        const message =
          groqResponse.status === 401
            ? 'GROQ_API_KEY tidak valid atau ditolak oleh layanan Groq.'
            : groqResponse.status === 429
              ? redactSecrets(`Batas laju (rate limit) Groq tercapai${upstreamMessage ? `: ${upstreamMessage}` : '. Coba lagi beberapa saat.'}`)
              : redactSecrets(`Layanan Groq mengembalikan status ${groqResponse.status}${upstreamMessage ? `: ${upstreamMessage}` : '.'}`);
        return { status, payload: { error: message } };
      }

      const groqData = await groqResponse.json();
      const assistantMsg = groqData?.choices?.[0]?.message;
      if (!assistantMsg) {
        return {
          status: 502,
          payload: { error: 'Respons analisis dari model AI kosong atau tidak lengkap.' },
        };
      }

      let roundReasoning = (assistantMsg.reasoning || assistantMsg.reasoning_content || '').trim();
      let cleanContent = typeof assistantMsg.content === 'string' ? assistantMsg.content : '';
      const thinkMatch = cleanContent.match(/<think>([\s\S]*?)<\/think>/i);
      if (thinkMatch) {
        if (!roundReasoning) roundReasoning = thinkMatch[1].trim();
        cleanContent = cleanContent.replace(/<think>[\s\S]*?<\/think>/gi, '').trim();
      }
      if (roundReasoning) {
        reasoningChunks.push(roundReasoning);
      }

      if (Array.isArray(assistantMsg.tool_calls) && assistantMsg.tool_calls.length > 0 && round < 2) {
        messages.push({
          role: 'assistant',
          content: cleanContent || null,
          tool_calls: assistantMsg.tool_calls,
        });

        for (const call of assistantMsg.tool_calls) {
          const fnName = call?.function?.name;
          const fnArgs = call?.function?.arguments;
          const resultObj = executeToolCall(fnName, fnArgs);
          executedToolCalls.push({ name: fnName, arguments: fnArgs, result: resultObj });
          messages.push({
            role: 'tool',
            tool_call_id: call.id,
            content: JSON.stringify(resultObj),
          });
        }
        continue;
      }

      if (!cleanContent && round < 2) {
        messages.push({
          role: 'user',
          content: 'Tuliskan ringkasan analisis singkat dalam Bahasa Indonesia berdasarkan hasil metrik dan tool di atas.',
        });
        continue;
      }

      finalMessage = { ...assistantMsg, content: cleanContent };
      break;
    }

    const analysis = finalMessage?.content?.trim();
    if (!analysis) {
      return {
        status: 502,
        payload: { error: 'Respons teks analisis dari model AI kosong.' },
      };
    }

    // Kalibrasi di belakang layar: hitung respons good/bad + segmentasi probabilistik + Looped Transformer Mini
    const featureVec = metricsBody.fitur
      ? [
          Number(metricsBody.fitur.aktivitas ?? 50),
          Number(metricsBody.fitur.kehalusan ?? 50),
          Number(metricsBody.fitur.variasi_objek ?? 40),
          Number(metricsBody.fitur.aktivitas_tangan ?? 50),
        ]
      : null;
    const probSegReport = computeProbabilisticSegmentationSummary({
      ratiosPct: metricsBody.segRatios || {},
      motionIntensity: Number(metricsBody.fitur?.aktivitas ?? 0) / 5,
      handCount: taxonomy.counts?.person ? 1 : 0,
      objectCounts: taxonomy.counts || {},
    });
    const implicitPolarity =
      metricsBody.feedback === 'bad' || (Number(metricsBody.skor) || 0) < 48 ? 'bad' : 'good';
    const pipelineUpdate = recordResponseFeedback({
      polarity: metricsBody.feedback || implicitPolarity,
      features: featureVec,
      score: Number.isFinite(Number(metricsBody.skor)) ? Number(metricsBody.skor) : null,
      entropy: probSegReport.normalizedEntropy,
      deviceProfile: metricsBody.deviceProfile || null,
      seed: 42,
    });
    const validatedWeights =
      pipelineUpdate.stages?.posttraining?.validatedWeights ||
      pipelineUpdate.stages?.training?.validatedWeights;
    const loopedEval = featureVec
      ? runLoopedTransformerInference(featureVec, {
          seed: 42,
          deviceProfile: metricsBody.deviceProfile || null,
        })
      : null;

    return {
      status: 200,
      payload: {
        model,
        analysis,
        reasoning: reasoningChunks.length > 0 ? reasoningChunks.join('\n\n') : null,
        toolCalls: executedToolCalls,
        taxonomy,
        behindTheScenes: {
          modelType: 'LoopedTransformerMini',
          status: pipelineUpdate.status,
          validatedWeights,
          goodResponses: pipelineUpdate.stages.pretraining.goodResponses,
          badResponses: pipelineUpdate.stages.pretraining.badResponses,
          posttraining: pipelineUpdate.stages.posttraining,
          probabilisticSegmentation: probSegReport,
          deviceSupport: pipelineUpdate.deviceSupport,
          rustAiBridge: rustPreAiBridge,
          triRuntimeHybrid: {
            architecture: triRuntimeHybrid.architecture,
            predictedNextPattern: triRuntimeHybrid.predictedNextPattern,
            crossRuntimeParity: triRuntimeHybrid.crossRuntimeParity,
            runtimes: triRuntimeHybrid.runtimes,
          },
          inference: loopedEval,
        },
      },
    };
  } catch (error) {
    const isTimeout = error?.name === 'TimeoutError' || error?.name === 'AbortError';
    console.error('Kesalahan komunikasi Groq:', error?.name || 'UnknownError');
    return {
      status: isTimeout ? 504 : 502,
      payload: {
        error: isTimeout
          ? 'Permintaan ke layanan Groq melebihi batas waktu.'
          : 'Gagal menghubungi layanan Groq. Periksa koneksi server dan coba lagi.',
      },
    };
  }
}

export default {
  async fetch(request) {
    const url = new URL(request.url, 'http://localhost');

    if (request.method === 'GET') {
      const action = url.searchParams.get('action');
      const labelsParam = url.searchParams.get('labels');
      const metricsParam = url.searchParams.get('metrics');

      if (action === 'taxonomy' || labelsParam) {
        const labels = (labelsParam || '')
          .split(',')
          .map((s) => s.trim())
          .filter(Boolean);
        return createJsonResponse({
          endpoint: '/api/analyze',
          action: 'taxonomy',
          taxonomy: summarizeTaxonomyList(labels),
        });
      }

      if (metricsParam) {
        if (Buffer.byteLength(metricsParam, 'utf8') > MAX_REQUEST_BYTES) {
          return createJsonResponse({ error: 'Ukuran parameter metrics melebihi batas 32 KB.' }, 413);
        }
        let parsed;
        try {
          parsed = JSON.parse(metricsParam);
        } catch {
          return createJsonResponse({ error: 'Format JSON pada query metrics tidak valid.' }, 400);
        }
        if (!isValidMetricsBody(parsed)) {
          return createJsonResponse({ error: 'Query metrics harus berupa objek JSON yang valid.' }, 400);
        }
        const rateMeta = await enforceRateLimit(request, {
          namespace: 'motionlens-analyze',
          maxRequests: 12,
          windowMs: 60000,
          burstMax: 5,
        });
        const rateHeaders = buildRateLimitHeaders(rateMeta);
        if (!rateMeta.allowed) {
          return createJsonResponse(
            { error: `Batas laju permintaan AI tercapai. Coba lagi dalam ${rateMeta.retryAfterSec} detik.` },
            429,
            rateHeaders
          );
        }
        const res = await runGroqAnalysis(parsed);
        return createJsonResponse(res.payload, res.status, rateHeaders);
      }

      return createJsonResponse({
        service: 'MotionLens AI, Rust Bridge Verification & Taxonomy Endpoint',
        model: (process.env.GROQ_MODEL || '').replace(/^\uFEFF/, '').trim() || DEFAULT_GROQ_MODEL,
        groqConfigured: Boolean(process.env.GROQ_API_KEY?.trim()),
        security: {
          apiKeyOnClient: false,
          serverSideEnvOnly: true,
          rateLimitPerMinute: 12,
          burstLimitPer10Seconds: 5,
          distributedRateLimit: Boolean(process.env.UPSTASH_REDIS_REST_URL && process.env.UPSTASH_REDIS_REST_TOKEN),
        },
        metricDefinitions: {
          score: 'Skor kualitas gerak 0-100 = rata-rata berbobot dari F1 Aktivitas, F2 Kehalusan, F3 Variasi Objek, dan F4 Aktivitas Tangan.',
          velocityUnits: {
            browserHandSpeed: 'unit ternormalisasi per frame (norm/frame, rentang 0-1.414) dan ekivalen per detik (norm/detik).',
            pythonOpticalFlow: 'piksel per frame (px/frame) pada resolusi Farneback 320x240.',
          },
          deterministicMeaning:
            'Segmentasi semantik 80x60 dihitung dengan aturan matematis tetap (delta RGB, jarak warna bounding box, dan kerangka tangan) tanpa keacakan sehingga input piksel yang identik selalu menghasilkan mask identik.',
        },
        methods: ['GET', 'POST'],
        tools: GROQ_TOOLS.map((t) => t.function.name),
        getUsage: {
          overview: '/api/analyze',
          taxonomy: '/api/analyze?action=taxonomy&labels=person,ballpoint,apple,cat',
          bridgeOverview: '/api/bridge?action=overview',
          accuracyBenchmark: '/api/bridge?action=accuracy_benchmark',
          analyzeViaQuery: '/api/analyze?metrics={"skor":78,"kelas":["person","apple"]}',
          calibrationEndpoints: [
            '/api/rl?action=overview',
            '/api/rl?action=benchmark',
            '/api/rl?action=train&algo=sac',
            '/api/rl?action=regression&algo=ppo',
            '/api/rl?action=export_rust_data&algo=sac',
          ],
        },
      });
    }

    if (request.method !== 'POST') {
      return createJsonResponse(
        { error: 'Metode tidak diizinkan. Gunakan GET atau POST.' },
        405,
        { Allow: 'GET, POST' }
      );
    }

    const contentType = String(request.headers.get('content-type') || '').toLowerCase();
    if (!contentType.includes('application/json')) {
      return createJsonResponse(
        { error: 'Content-Type harus application/json.' },
        415
      );
    }

    const rateMeta = await enforceRateLimit(request, {
      namespace: 'motionlens-analyze',
      maxRequests: 12,
      windowMs: 60000,
      burstMax: 5,
    });
    const rateHeaders = buildRateLimitHeaders(rateMeta);
    if (!rateMeta.allowed) {
      return createJsonResponse(
        { error: `Batas laju permintaan AI tercapai. Coba lagi dalam ${rateMeta.retryAfterSec} detik.` },
        429,
        rateHeaders
      );
    }

    const contentLengthHeader = request.headers.get('content-length');
    if (contentLengthHeader) {
      const contentLength = Number(contentLengthHeader);
      if (Number.isFinite(contentLength) && contentLength > MAX_REQUEST_BYTES) {
        return createJsonResponse(
          { error: 'Ukuran payload melebihi batas maksimal 32 KB.' },
          413
        );
      }
    }

    let rawBody;
    try {
      rawBody = await request.text();
    } catch {
      return createJsonResponse({ error: 'Gagal membaca body permintaan.' }, 400);
    }

    if (!rawBody || Buffer.byteLength(rawBody, 'utf8') > MAX_REQUEST_BYTES) {
      return createJsonResponse(
        {
          error: rawBody
            ? 'Ukuran payload melebihi batas maksimal 32 KB.'
            : 'Body permintaan tidak boleh kosong.',
        },
        rawBody ? 413 : 400
      );
    }

    let metricsBody;
    try {
      metricsBody = JSON.parse(rawBody);
    } catch {
      return createJsonResponse({ error: 'Format JSON tidak valid.' }, 400);
    }

    if (!isValidMetricsBody(metricsBody)) {
      return createJsonResponse(
        { error: 'Payload harus berupa objek JSON metrik yang valid.' },
        400
      );
    }

    const res = await runGroqAnalysis(metricsBody);
    return createJsonResponse(res.payload, res.status, rateHeaders);
  },
};
