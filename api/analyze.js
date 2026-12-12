// Endpoint Vercel untuk analisis metrik gerak dan klasifikasi taksonomi objek melalui Groq API.
// Mendukung GET (informasi endpoint, taksonomi, & kueri ringkas) serta POST (analisis lengkap dengan reasoning & function calling).

import { summarizeTaxonomyList } from '../lib/taxonomy.js';
import {
  trainAndBenchmarkAlgorithm,
  recordResponseFeedback,
  runLoopedTransformerInference,
} from '../lib/rl/benchmark.js';

const GROQ_ENDPOINT = 'https://api.groq.com/openai/v1/chat/completions';
const DEFAULT_GROQ_MODEL = 'qwen/qwen3.8-27b';
const MAX_REQUEST_BYTES = 32768;
const MAX_USER_CONTENT_CHARS = 6000;
const REQUEST_TIMEOUT_MS = 25000;

const SYSTEM_PROMPT =
  'Kamu analis gerak video & visi komputer. Dari metrik JSON (aktivitas, kehalusan, variasi objek, aktivitas tangan, skor, daftar kelas), gunakan tool bila perlu untuk memeriksa taksonomi benda (person/human, buah, benda hidup vs benda mati) dan benchmark RL, lalu beri ringkasan, kekuatan, kelemahan, dan 3 saran perbaikan dalam Bahasa Indonesia, singkat.';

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
      name: 'get_rl_policy_summary',
      description:
        'Mengambil metrik training dan performa lapangan dari algoritma RL (PPO, SAC, TD-MPC, World-Model MBPO, BC, IQL, GAIL, Bootstrapped-SAC) pada benchmark standar.',
      parameters: {
        type: 'object',
        properties: {
          algorithm: {
            type: 'string',
            enum: ['ppo', 'sac', 'td_mpc', 'world_model_mbpo', 'bc', 'iql', 'gail', 'bootstrapped_sac'],
            description: 'Nama algoritma RL/imitation yang dievaluasi.',
          },
        },
        required: ['algorithm'],
      },
    },
  },
  {
    type: 'function',
    function: {
      name: 'evaluate_rust_training_readiness',
      description:
        'Menghitung skor berbobot dan memeriksa kesiapan vektor fitur [F1,F2,F3,F4] untuk modul Rust scorer.',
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
];

function createJsonResponse(payload, status = 200, extraHeaders = {}) {
  return Response.json(payload, {
    status,
    headers: {
      'Cache-Control': 'no-store',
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
    const labels = Array.isArray(args.labels) ? args.labels : [];
    return summarizeTaxonomyList(labels);
  }

  if (name === 'get_rl_policy_summary') {
    const algo = args.algorithm || 'sac';
    const result = trainAndBenchmarkAlgorithm(algo, { seed: 42 });
    return {
      algorithm: result.algorithm,
      trainingMetrics: result.trainingMetrics,
      fieldMetrics: result.benchmark.fieldMetrics,
      meanBenchmarkReturn: result.benchmark.meanBenchmarkReturn,
    };
  }

  if (name === 'evaluate_rust_training_readiness') {
    const f = Array.isArray(args.features) ? args.features.map(Number) : [0, 0, 0, 0];
    const w = Array.isArray(args.weights) ? args.weights.map(Number) : [0.35, 0.25, 0.2, 0.2];
    const wSum = w.reduce((a, b) => a + b, 0);
    const score = wSum > 0 ? f.reduce((acc, v, i) => acc + v * (w[i] || 0), 0) / wSum : 0;
    return {
      rustCompatiblePayload: { f, w },
      weightedScore: Number(score.toFixed(2)),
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
  const serializedMetrics = JSON.stringify(metricsBody).slice(0, MAX_USER_CONTENT_CHARS);
  const taxonomy = summarizeTaxonomyList(Array.isArray(metricsBody.kelas) ? metricsBody.kelas : []);

  const messages = [
    { role: 'system', content: SYSTEM_PROMPT },
    { role: 'user', content: serializedMetrics },
  ];

  const executedToolCalls = [];
  let finalMessage = null;

  try {
    for (let round = 0; round < 3; round += 1) {
      const requestBody = {
        model,
        temperature: 0.3,
        messages,
        tools: GROQ_TOOLS,
        tool_choice: round === 0 ? 'auto' : 'none',
      };

      // Aktifkan reasoning terstruktur khusus model dengan dukungan reasoning seperti qwen/qwen3.8-27b
      if (model.includes('qwen') || model.includes('gpt-oss')) {
        requestBody.reasoning_effort = 'default';
        requestBody.reasoning_format = 'parsed';
      }

      const groqResponse = await fetch(GROQ_ENDPOINT, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          Authorization: `Bearer ${apiKey}`,
        },
        body: JSON.stringify(requestBody),
        signal: AbortSignal.timeout(REQUEST_TIMEOUT_MS),
      });

      if (!groqResponse.ok) {
        const errorPayload = await groqResponse.json().catch(() => null);
        const upstreamMessage = errorPayload?.error?.message;
        const status = groqResponse.status === 429 ? 429 : 502;
        const message =
          groqResponse.status === 401
            ? 'GROQ_API_KEY tidak valid atau ditolak oleh layanan Groq.'
            : groqResponse.status === 429
              ? 'Batas laju (rate limit) Groq tercapai. Coba lagi beberapa saat.'
              : `Layanan Groq mengembalikan status ${groqResponse.status}${upstreamMessage ? `: ${upstreamMessage}` : '.'}`;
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

      if (Array.isArray(assistantMsg.tool_calls) && assistantMsg.tool_calls.length > 0 && round < 2) {
        messages.push({
          role: 'assistant',
          content: assistantMsg.content || null,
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

      finalMessage = assistantMsg;
      break;
    }

    const analysis = finalMessage?.content?.trim();
    if (!analysis) {
      return {
        status: 502,
        payload: { error: 'Respons teks analisis dari model AI kosong.' },
      };
    }

    // Kalibrasi di belakang layar: hitung respons good/bad + Looped Transformer Mini
    const featureVec = metricsBody.fitur
      ? [
          Number(metricsBody.fitur.aktivitas ?? 50),
          Number(metricsBody.fitur.kehalusan ?? 50),
          Number(metricsBody.fitur.variasi_objek ?? 40),
          Number(metricsBody.fitur.aktivitas_tangan ?? 50),
        ]
      : null;
    const implicitPolarity =
      metricsBody.feedback === 'bad' || (Number(metricsBody.skor) || 0) < 48 ? 'bad' : 'good';
    const pipelineUpdate = recordResponseFeedback({
      polarity: metricsBody.feedback || implicitPolarity,
      features: featureVec,
      score: Number.isFinite(Number(metricsBody.skor)) ? Number(metricsBody.skor) : null,
      seed: 42,
    });
    const loopedEval = featureVec ? runLoopedTransformerInference(featureVec, { seed: 42 }) : null;

    return {
      status: 200,
      payload: {
        model,
        analysis,
        reasoning: finalMessage?.reasoning?.trim() || null,
        toolCalls: executedToolCalls,
        taxonomy,
        behindTheScenes: {
          modelType: 'LoopedTransformerMini',
          status: pipelineUpdate.status,
          validatedWeights: pipelineUpdate.stages.training.validatedWeights,
          goodResponses: pipelineUpdate.stages.pretraining.goodResponses,
          badResponses: pipelineUpdate.stages.pretraining.badResponses,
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
        const res = await runGroqAnalysis(parsed);
        return createJsonResponse(res.payload, res.status);
      }

      return createJsonResponse({
        service: 'MotionLens AI & Taxonomy Endpoint',
        model: (process.env.GROQ_MODEL || '').replace(/^\uFEFF/, '').trim() || DEFAULT_GROQ_MODEL,
        groqConfigured: Boolean(process.env.GROQ_API_KEY?.trim()),
        methods: ['GET', 'POST'],
        tools: GROQ_TOOLS.map((t) => t.function.name),
        getUsage: {
          overview: '/api/analyze',
          taxonomy: '/api/analyze?action=taxonomy&labels=person,ballpoint,apple,cat',
          analyzeViaQuery: '/api/analyze?metrics={"skor":78,"kelas":["person","apple"]}',
          rlEndpoints: [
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
    return createJsonResponse(res.payload, res.status);
  },
};
