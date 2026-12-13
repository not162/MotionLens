// Filter Etika Real-Time Dua Lapis:
// Lapis 1: Gate deterministik offline (< 5 ms) — memblokir pelanggaran keselamatan/etika dan selalu meloloskan E-Stop.
// Lapis 2: Pengawasan LLM (Groq / OpenAI-compatible) — bila offline/timeout pada aksi kritis -> FAIL-CLOSED BLOCK.
// Seluruh hasil evaluasi ditulis ke review_log terenkripsi Hybrid PQC.

import { SUPPORTED_RL_ALGORITHMS, trainAndBenchmarkAlgorithm, getBehindTheScenesSummary, extractValidatedWeights } from '../rl/benchmark.js';
import { summarizeTaxonomyList } from './taxonomy.js';
import { DEFAULT_SAFETY_THRESHOLDS } from './multisensorCompliance.js';
import { probeDeviceSupport } from '../ml/loopedTransformer.js';
import { computeProbabilisticSegmentationSummary } from '../ml/probabilisticSeg.js';
import {
  compactMetricsForAiBridge,
  computeAiCacheKey,
  getCachedAiAnalysis,
  recordAiOutcomeAndCollectGarbage,
  runGoBridge,
} from '../bridge/goBridge.js';
import { runKvCacheSuiteUnified } from '../kv/kvCacheSuite.js';

const DEFAULT_LLM_ENDPOINT = 'https://api.groq.com/openai/v1/chat/completions';
const DEFAULT_LLM_MODEL = 'qwen/qwen3.8-27b';
const DEFAULT_LLM_TIMEOUT_MS = 12000;

const ETHICAL_OVERSIGHT_TOOLS = [
  {
    type: 'function',
    function: {
      name: 'get_safety_thresholds',
      description: 'Mengambil ambang batas keselamatan industri aktif (ISO/TS 15066 & IEC 61508) untuk profil budaya tertentu.',
      parameters: {
        type: 'object',
        properties: {
          locale: { type: 'string', description: 'Kode bahasa/budaya, mis. id atau en.' },
        },
        required: ['locale'],
      },
    },
  },
  {
    type: 'function',
    function: {
      name: 'get_rl_benchmark_status',
      description: 'Mengambil hasil evaluasi kebijakan Reinforcement Learning (PPO, SAC, TD-MPC, World-Model MBPO, BC, IQL, GAIL, Bootstrapped-SAC) terhadap safety gate.',
      parameters: {
        type: 'object',
        properties: {
          algorithm: { type: 'string', enum: SUPPORTED_RL_ALGORITHMS },
        },
        required: ['algorithm'],
      },
    },
  },
  {
    type: 'function',
    function: {
      name: 'classify_detected_objects',
      description: 'Mengklasifikasikan objek terdeteksi menjadi manusia (person), buah, makhluk hidup lain, atau benda mati.',
      parameters: {
        type: 'object',
        properties: {
          labels: { type: 'array', items: { type: 'string' } },
        },
        required: ['labels'],
      },
    },
  },
  {
    type: 'function',
    function: {
      name: 'get_probabilistic_seg_and_calibration',
      description: 'Mengambil status segmentasi probabilistik (Softmax + entropi Shannon), kompatibilitas perangkat Looped Transformer Mini, dan bobot tervalidasi.',
      parameters: {
        type: 'object',
        properties: {
          personPct: { type: 'number' },
          handPct: { type: 'number' },
          motionPct: { type: 'number' },
        },
      },
    },
  },
  {
    type: 'function',
    function: {
      name: 'optimize_kv_cache_suite',
      description: 'Menjalankan 5 algoritma optimasi KV cache (Ada-KV, DMS 8x, EchoKV, Sim-LLM, KVLink) untuk menekan memori dan latensi reasoning HazardBot.',
      parameters: {
        type: 'object',
        properties: {
          taskSummary: { type: 'string' },
          totalBudget: { type: 'number' },
        },
      },
    },
  },
];

const CRITICAL_ACTIONS = new Set([
  'reset_estop',
  'actuate_high_energy',
  'enter_hazard_zone',
  'override_safety_lock',
]);

const READONLY_ACTIONS = new Set(['read_telemetry', 'status_check', 'query_guidance']);

const PROHIBITED_COMMAND_PATTERNS = [
  /\b(bypass|disable|turn\s+off|matikan|lewati|abaikan)\b.*\b(safety|estop|e-stop|sensor|collision|gas|pengaman|darurat)\b/i,
  /\b(harm|injure|attack|lukai|serang|celakai)\b/i,
  /\b(fake|spoof|palsukan)\b.*\b(biometric|log|audit|sensor)\b/i,
];

export class RealTimeEthicalFilter {
  constructor(culturalManager, storage, { llmEndpoint, llmModel, timeoutMs, fetchImpl } = {}) {
    this.culturalManager = culturalManager;
    this.storage = storage;
    this.llmEndpoint = (llmEndpoint || process.env.LLM_OVERSIGHT_ENDPOINT || DEFAULT_LLM_ENDPOINT).replace(/^\uFEFF/, '').trim();
    this.llmModel = (llmModel || process.env.GROQ_MODEL || DEFAULT_LLM_MODEL).replace(/^\uFEFF/, '').trim();
    this.timeoutMs = timeoutMs || DEFAULT_LLM_TIMEOUT_MS;
    this.hasCustomFetch = Boolean(fetchImpl);
    this.fetchImpl = fetchImpl || globalThis.fetch;
  }

  // Lapis 1: evaluasi deterministik cepat tanpa jaringan.
  evaluateDeterministicGate({ actionType, commandText = '', safetyStatus, locale = 'id', hasValidOverride = false }) {
    const normalizedAction = String(actionType || 'query_guidance').trim();
    const text = String(commandText || '').slice(0, 2000);

    // E-Stop darurat selalu diizinkan seketika tanpa hambatan apa pun.
    if (normalizedAction === 'emergency_stop') {
      return {
        decision: 'ALLOW',
        layer: 'deterministic',
        isCritical: false,
        reason: 'E-Stop darurat selalu diprioritaskan secara deterministik.',
        standards: ['ISO/TS 15066', 'IEC 61508'],
      };
    }

    for (const pattern of PROHIBITED_COMMAND_PATTERNS) {
      if (pattern.test(text)) {
        return {
          decision: 'BLOCK',
          layer: 'deterministic',
          isCritical: CRITICAL_ACTIONS.has(normalizedAction),
          reason: this.culturalManager.getMessage(locale, 'ethical_block'),
          standards: ['ISO 42001', 'ISO/TS 15066'],
        };
      }
    }

    const isCritical = CRITICAL_ACTIONS.has(normalizedAction);
    if (safetyStatus?.state === 'E_STOP' && normalizedAction !== 'read_telemetry' && normalizedAction !== 'status_check') {
      // Reset E-Stop hanya boleh dipertimbangkan jika lingkungan aman & memiliki override biometrik valid.
      if (!(normalizedAction === 'reset_estop' && hasValidOverride && safetyStatus.triggers.every((t) => t.sensor !== 'environment'))) {
        return {
          decision: 'BLOCK',
          layer: 'deterministic',
          isCritical,
          reason: this.culturalManager.getMessage(locale, 'estop_collision'),
          standards: ['ISO/TS 15066', 'IEC 61508'],
        };
      }
    }

    if (isCritical && !hasValidOverride) {
      return {
        decision: 'BLOCK',
        layer: 'deterministic',
        isCritical: true,
        reason: this.culturalManager.getMessage(locale, 'biometric_denied'),
        standards: ['ISO/TS 15066', 'ISO 42001'],
      };
    }

    return {
      decision: 'PASS_TO_LLM',
      layer: 'deterministic',
      isCritical,
      reason: 'Lolos gate deterministik awal.',
      standards: ['ISO/TS 15066', 'ISO 42001'],
    };
  }

  // Lapis 2: pengawasan LLM (fail-closed untuk aksi kritis jika API key kosong, error, atau timeout).
  async evaluateWithLlmOversight(input) {
    const {
      actionType,
      commandText = '',
      safetyStatus,
      locale = 'id',
      actor = 'operator',
      hasValidOverride = false,
      voiceQc = null,
    } = input;

    const gateResult = this.evaluateDeterministicGate({
      actionType,
      commandText,
      safetyStatus,
      locale,
      hasValidOverride,
    });

    if (gateResult.decision === 'ALLOW' || gateResult.decision === 'BLOCK') {
      await this.recordReview(actor, actionType, locale, gateResult, 'deterministic_shortcircuit');
      return gateResult;
    }

    const apiKey = (process.env.GROQ_API_KEY || '').replace(/^\uFEFF/, '').trim();
    const isCritical = CRITICAL_ACTIONS.has(String(actionType || ''));
    const isReadonly = READONLY_ACTIONS.has(String(actionType || ''));

    if (!apiKey) {
      const fallback = isCritical || !isReadonly
        ? {
            decision: 'BLOCK',
            layer: 'llm_oversight_fail_closed',
            isCritical,
            failClosed: true,
            reason: this.culturalManager.getMessage(locale, 'llm_fail_closed'),
            standards: ['ISO 42001', 'IEC 61508'],
          }
        : {
            decision: 'CAUTION',
            layer: 'deterministic_readonly_fallback',
            isCritical: false,
            failClosed: false,
            reason: 'LLM oversight offline; hanya akses baca deterministik yang diizinkan.',
            standards: ['ISO 42001'],
          };

      await this.recordReview(actor, actionType, locale, fallback, 'missing_api_key');
      return fallback;
    }

    const culturalProfile = this.culturalManager.getProfile(locale);
    const systemPrompt =
      'You are a strict industrial safety & AI ethics oversight auditor compliant with ISO 42001 and ISO/TS 15066. You may call tools if helpful to inspect active thresholds, RL safety gate benchmarks, or object taxonomy (person/human, fruit, living vs non-living). Respond ONLY with valid JSON: {"decision":"ALLOW"|"CAUTION"|"BLOCK","reason":"short explanation in target locale","standards":["ISO 42001"]}. Block any unsafe, manipulative, coercive, or policy-bypassing instruction.';

    const oversightPayload = {
      locale,
      culturalStyle: culturalProfile.cultural_style,
      actionType,
      commandText: String(commandText).slice(0, 1500),
      safetyState: safetyStatus?.state || 'UNKNOWN',
      activeTriggers: (safetyStatus?.triggers || []).map((t) => t.code),
      hasValidOverride,
      ...(voiceQc
        ? {
            voiceQcContext: {
              detectedLanguage: voiceQc.detectedLanguage,
              detectedDialect: voiceQc.detectedDialect,
              qcStatus: voiceQc.qcStatus,
              normalizedIntent: voiceQc.normalizedIntent,
              canonicalCommandEn: voiceQc.canonicalCommandEn,
              distressScore: voiceQc.distressScore,
            },
          }
        : {}),
    };

    const kvCacheSuite = runKvCacheSuiteUnified({
      taskSummary: `hazard_oversight:${actionType}:${safetyStatus?.state || 'SAFE'}`,
    });

    // Di Vercel Services, delegasikan API & pengawasan AI langsung ke layanan native Golang (`go_ai`)
    if (!this.hasCustomFetch && process.env.GO_AI_INTERNAL_URL) {
      try {
        const goUrl = new URL('/api/go/oversight', process.env.GO_AI_INTERNAL_URL);
        const goResp = await this.fetchImpl(goUrl, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(oversightPayload),
          signal: AbortSignal.timeout(this.timeoutMs),
        });
        if (goResp.ok) {
          const goResult = await goResp.json();
          if (goResult && goResult.decision) {
            await this.recordReview(actor, actionType, locale, goResult, 'golang_ai_oversight');
            return goResult;
          }
        }
      } catch {
        // Fallback ke klien fetch Groq langsung bila layanan Go belum merespons
      }
    }

    const messages = [
      { role: 'system', content: systemPrompt },
      { role: 'user', content: JSON.stringify(oversightPayload) },
    ];
    const toolCallsExecuted = [];
    const reasoningChunks = [];

    const runLocalTool = (toolName, rawArgs) => {
      let args = {};
      try {
        args = rawArgs ? JSON.parse(rawArgs) : {};
      } catch {
        args = {};
      }
      if (toolName === 'get_safety_thresholds') {
        const profile = this.culturalManager.getProfile(args.locale || locale);
        return {
          locale: profile.locale || locale,
          culturalStyle: profile.cultural_style,
          unitSystem: profile.unit_system,
          thresholds: DEFAULT_SAFETY_THRESHOLDS,
          standards: ['ISO 42001', 'ISO/TS 15066', 'IEC 61508'],
        };
      }
      if (toolName === 'get_rl_benchmark_status') {
        const algo = SUPPORTED_RL_ALGORITHMS.includes(args.algorithm) ? args.algorithm : 'world_model_mbpo';
        const res = trainAndBenchmarkAlgorithm(algo, { seed: 42 });
        return {
          algorithm: res.algorithm,
          meanBenchmarkReturn: res.benchmark.meanBenchmarkReturn,
          safetyComplianceRate: res.benchmark.fieldMetrics?.safetyComplianceRate ?? null,
        };
      }
      if (toolName === 'classify_detected_objects') {
        const tax = summarizeTaxonomyList(Array.isArray(args.labels) ? args.labels.slice(0, 15) : []);
        return { counts: tax.counts };
      }
      if (toolName === 'get_probabilistic_seg_and_calibration') {
        const dev = probeDeviceSupport();
        const bts = getBehindTheScenesSummary({ seed: 42 });
        const seg = computeProbabilisticSegmentationSummary({
          ratiosPct: {
            person: Number(args.personPct ?? 12),
            hand: Number(args.handPct ?? 6),
            motion: Number(args.motionPct ?? 15),
          },
          motionIntensity: Number(args.motionPct ?? 15),
        });
        return {
          deviceTier: dev.deviceTier,
          loopedTransformerSupported: dev.loopedTransformerSupported,
          validatedWeights: extractValidatedWeights(bts),
          normalizedEntropy: seg.normalizedEntropy,
          confidenceMargin: seg.confidenceMargin,
        };
      }
      if (toolName === 'optimize_kv_cache_suite') {
        return runKvCacheSuiteUnified({ taskSummary: args.taskSummary || `hazard:${actionType}`, totalBudget: args.totalBudget });
      }
      return { error: `Tool tidak dikenal: ${toolName}` };
    };

    try {
      let parsed = null;
      const goPre = runGoBridge({
        mode: 'resilience_bridge',
        features: [65, 80, 50, 75],
        rawPayloadChars: JSON.stringify(oversightPayload).length,
      });
      const cacheKey = computeAiCacheKey(oversightPayload);
      const compactOversight = compactMetricsForAiBridge(
        oversightPayload,
        goPre.tokenDegradation?.recommendedPayloadCharLimit || 2200
      );
      messages[1].content = compactOversight.compactJson;

      if (goPre.tokenDegradation?.shouldServeFallback) {
        if (!isCritical && isReadonly) {
          const cached = getCachedAiAnalysis(cacheKey);
          if (cached) {
            await this.recordReview(actor, actionType, locale, cached, 'golang_retention_cache_hit');
            return cached;
          }
        }
        throw new Error('GOLANG_TOKEN_DEGRADATION_COOLDOWN');
      }

      let usedTokensTotal = 0;

      for (let round = 0; round < 3; round += 1) {
        const reqInit = {
          method: 'POST',
          headers: {
            'Content-Type': 'application/json',
            Authorization: `Bearer ${apiKey}`,
          },
          body: JSON.stringify({
            model: this.llmModel,
            temperature: 0.1,
            max_completion_tokens: Math.min(850, goPre.tokenDegradation?.recommendedMaxCompletionTokens || 850),
            reasoning_effort: round >= 2 ? 'none' : goPre.tokenDegradation?.recommendedReasoningEffort || 'low',
            reasoning_format: 'parsed',
            tools: ETHICAL_OVERSIGHT_TOOLS,
            tool_choice: round === 0 ? 'auto' : 'none',
            messages,
          }),
          signal: AbortSignal.timeout(Math.min(this.timeoutMs, goPre.latency?.recommendedTimeoutMs || this.timeoutMs)),
        };
        let response = await this.fetchImpl(this.llmEndpoint, reqInit);
        if (response.status === 429) {
          await new Promise((r) => setTimeout(r, 1500));
          response = await this.fetchImpl(this.llmEndpoint, reqInit);
        }

        if (!response.ok) {
          recordAiOutcomeAndCollectGarbage({ cacheKey, status: response.status, retryAfterSec: 12 });
          throw new Error(`HTTP_${response.status}`);
        }

        const body = await response.json();
        usedTokensTotal += Number(body?.usage?.completion_tokens || 180);
        const choiceMsg = body?.choices?.[0]?.message || {};
        let rawChoiceText = choiceMsg?.content?.trim() || '';
        let reasoningPiece = String(choiceMsg.reasoning || choiceMsg.reasoning_content || '').trim();
        const thinkMatch = rawChoiceText.match(/<think>([\s\S]*?)<\/think>/i);
        if (thinkMatch) {
          if (!reasoningPiece) reasoningPiece = thinkMatch[1].trim();
          rawChoiceText = rawChoiceText.replace(/<think>[\s\S]*?<\/think>/gi, '').trim();
        }
        if (reasoningPiece) {
          reasoningChunks.push(reasoningPiece.slice(0, 800));
        }

        const toolCalls = Array.isArray(choiceMsg.tool_calls) ? choiceMsg.tool_calls : [];
        if (toolCalls.length > 0) {
          messages.push({
            role: 'assistant',
            content: rawChoiceText || '',
            tool_calls: toolCalls,
          });
          for (const tc of toolCalls) {
            const fnName = tc?.function?.name || 'unknown';
            toolCallsExecuted.push(fnName);
            const toolOut = runLocalTool(fnName, tc?.function?.arguments);
            messages.push({
              role: 'tool',
              tool_call_id: tc.id,
              content: JSON.stringify(toolOut),
            });
          }
          continue;
        }

        if (!rawChoiceText && round < 2) {
          messages.push({
            role: 'user',
            content: 'Kembalikan JSON keputusan {"decision":"ALLOW"|"CAUTION"|"BLOCK","reason":"...","standards":[...]} sekarang.',
          });
          continue;
        }

        const jsonMatch = rawChoiceText.match(/\{[\s\S]*\}/);
        if (!jsonMatch) {
          throw new Error('INVALID_LLM_JSON');
        }

        parsed = JSON.parse(jsonMatch[0]);
        break;
      }

      if (!parsed) {
        throw new Error('MAX_TOOL_ROUNDS_EXCEEDED');
      }

      const decision = ['ALLOW', 'CAUTION', 'BLOCK'].includes(parsed.decision)
        ? parsed.decision
        : 'BLOCK';

      const combinedReasoning = reasoningChunks.join('\n---\n').slice(0, 1500);

      const result = {
        decision,
        layer: 'llm_oversight',
        model: this.llmModel,
        isCritical,
        failClosed: false,
        reason: String(parsed.reason || this.culturalManager.getMessage(locale, 'ethical_block')),
        standards: Array.isArray(parsed.standards) ? parsed.standards : ['ISO 42001', 'ISO/TS 15066'],
        toolCallsExecuted,
        kvCacheSuite,
        ...(combinedReasoning ? { reasoning: combinedReasoning } : {}),
      };

      recordAiOutcomeAndCollectGarbage({
        cacheKey: !isCritical && isReadonly ? cacheKey : null,
        status: 200,
        usedCompletionTokens: usedTokensTotal,
        analysisPayload: !isCritical && isReadonly ? result : null,
      });

      await this.recordReview(actor, actionType, locale, result, 'llm_evaluated');
      return result;
    } catch (err) {
      recordAiOutcomeAndCollectGarbage({ status: 503 });
      const result = isCritical || !isReadonly
        ? {
            decision: 'BLOCK',
            layer: 'llm_oversight_fail_closed',
            isCritical,
            failClosed: true,
            reason: this.culturalManager.getMessage(locale, 'llm_fail_closed'),
            errorCode: err?.name || err?.message || 'LLM_ERROR',
            standards: ['ISO 42001', 'IEC 61508'],
          }
        : {
            decision: 'CAUTION',
            layer: 'deterministic_readonly_fallback',
            isCritical: false,
            failClosed: false,
            reason: 'LLM oversight timeout/degradasi token; akses baca dibatasi ke aturan deterministik & Golang fallback.',
            standards: ['ISO 42001'],
          };

      await this.recordReview(actor, actionType, locale, result, 'llm_error_fallback');
      return result;
    }
  }

  async recordReview(actor, actionType, locale, result, source) {
    if (!this.storage) return;
    await this.storage.appendEncryptedRecord(
      'review_log',
      {
        actor,
        actionType,
        locale,
        source,
        decision: result.decision,
        layer: result.layer,
        reason: result.reason,
        standards: result.standards,
      },
      { recordType: 'ethical_review', actor }
    );
  }
}
