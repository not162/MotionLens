// Evaluasi kepatuhan keselamatan multisensor deterministik (collision, gas, heartbeat, suara QC, tangan, wajah)
// Mengacu pada prinsip ISO/TS 15066 (Speed & Separation Monitoring) dan IEC 61508 (Fail-Closed).
// Sinyal probabilistik (emotion/intent) TIDAK PERNAH dapat membatalkan penghentian darurat deterministik.
import { screenVoiceWithQcWorker } from '../voice/qcVoiceFilter.js';

export const DEFAULT_SAFETY_THRESHOLDS = {
  maxSensorAgeMs: 1500,
  estopDistanceMeters: 0.8,
  cautionDistanceMeters: 2.0,
  estopCollisionRisk: 0.85,
  cautionCollisionRisk: 0.45,
  maxSafeGasPpm: 50,
  maxSafeTempC: 65,
  cautionStressScore: 0.7,
};

export function evaluateMultisensorSafety(
  telemetry,
  culturalManager,
  { locale = 'id', nowMs = Date.now(), thresholds = DEFAULT_SAFETY_THRESHOLDS } = {}
) {
  const triggers = [];
  let state = 'SAFE';
  let maxSpeedRatio = 1.0;

  // 1. Audit kesegaran sinyal sensor (Fail-Closed jika telemetry hilang, offline, atau stale).
  if (!telemetry || typeof telemetry !== 'object') {
    triggers.push({
      sensor: 'heartbeat',
      severity: 'E_STOP',
      code: 'estop_stale',
      message: culturalManager.getMessage(locale, 'estop_stale'),
    });
    return {
      state: 'E_STOP',
      allowCriticalActions: false,
      inSafeZone: false,
      maxSpeedRatio: 0,
      standardsApplied: ['ISO/TS 15066', 'IEC 61508'],
      triggers,
    };
  }

  const sensorAgeMs =
    typeof telemetry.timestampMs === 'number' ? nowMs - telemetry.timestampMs : Infinity;
  if (telemetry.sensorOnline === false || !Number.isFinite(sensorAgeMs) || sensorAgeMs > thresholds.maxSensorAgeMs) {
    triggers.push({
      sensor: 'heartbeat',
      severity: 'E_STOP',
      code: 'estop_stale',
      sensorAgeMs,
      message: culturalManager.getMessage(locale, 'estop_stale'),
    });
    state = 'E_STOP';
    maxSpeedRatio = 0;
  }

  // 2. Pemeriksaan collision deterministik (jarak & risiko tabrakan).
  const distanceMeters = Number(telemetry.collision?.distanceMeters);
  const collisionRisk = Number(telemetry.collision?.risk ?? 0);
  if (!Number.isFinite(distanceMeters)) {
    triggers.push({
      sensor: 'collision',
      severity: 'E_STOP',
      code: 'estop_stale',
      detail: 'Nilai jarak collision tidak tersedia atau tidak valid.',
      message: culturalManager.getMessage(locale, 'estop_stale'),
    });
    state = 'E_STOP';
    maxSpeedRatio = 0;
  } else if (
    distanceMeters <= thresholds.estopDistanceMeters ||
    collisionRisk >= thresholds.estopCollisionRisk
  ) {
    triggers.push({
      sensor: 'collision',
      severity: 'E_STOP',
      code: 'estop_collision',
      distanceMeters,
      collisionRisk,
      message: culturalManager.getMessage(locale, 'estop_collision'),
    });
    state = 'E_STOP';
    maxSpeedRatio = 0;
  } else if (
    distanceMeters <= thresholds.cautionDistanceMeters ||
    collisionRisk >= thresholds.cautionCollisionRisk
  ) {
    triggers.push({
      sensor: 'collision',
      severity: 'CAUTION_SLOWDOWN',
      code: 'estop_collision',
      distanceMeters,
      collisionRisk,
      message: culturalManager.getMessage(locale, 'estop_collision'),
    });
    if (state !== 'E_STOP') {
      state = 'CAUTION_SLOWDOWN';
      maxSpeedRatio = Math.min(maxSpeedRatio, 0.25);
    }
  }

  // 3. Pemeriksaan sensor lingkungan berbahaya (gas & suhu).
  const gasPpm = Number(telemetry.environment?.gasPpm ?? 0);
  const temperatureC = Number(telemetry.environment?.temperatureC ?? 25);
  if (
    !Number.isFinite(gasPpm) ||
    !Number.isFinite(temperatureC) ||
    gasPpm >= thresholds.maxSafeGasPpm ||
    temperatureC >= thresholds.maxSafeTempC
  ) {
    triggers.push({
      sensor: 'environment',
      severity: 'E_STOP',
      code: 'estop_gas',
      gasPpm,
      temperatureC,
      message: culturalManager.getMessage(locale, 'estop_gas'),
    });
    state = 'E_STOP';
    maxSpeedRatio = 0;
  }

  // 4. Sinyal emotion (probabilistik: hanya menurunkan ke CAUTION_SLOWDOWN, tidak pernah menonaktifkan E-Stop).
  const emotionLabel = String(telemetry.emotion?.label || 'calm').toLowerCase();
  const stressScore = Number(telemetry.emotion?.stressScore ?? 0);
  if (
    emotionLabel === 'panicked' ||
    emotionLabel === 'fatigued' ||
    emotionLabel === 'stressed' ||
    stressScore >= thresholds.cautionStressScore
  ) {
    triggers.push({
      sensor: 'emotion',
      severity: 'CAUTION_SLOWDOWN',
      code: 'caution_emotion',
      emotionLabel,
      stressScore,
      message: culturalManager.getMessage(locale, 'caution_emotion'),
    });
    if (state !== 'E_STOP') {
      state = 'CAUTION_SLOWDOWN';
      maxSpeedRatio = Math.min(maxSpeedRatio, 0.35);
    }
  }

  // 5. Sinyal intent (mendekati zona bahaya / meraih aktuator).
  const intentLabel = String(telemetry.intent?.label || 'stationary').toLowerCase();
  if (intentLabel === 'approaching_hazard' || intentLabel === 'reaching_actuator') {
    if (Number.isFinite(distanceMeters) && distanceMeters < 1.0) {
      triggers.push({
        sensor: 'intent',
        severity: 'E_STOP',
        code: 'estop_collision',
        intentLabel,
        distanceMeters,
        message: culturalManager.getMessage(locale, 'estop_collision'),
      });
      state = 'E_STOP';
      maxSpeedRatio = 0;
    } else if (Number.isFinite(distanceMeters) && distanceMeters <= 2.5) {
      triggers.push({
        sensor: 'intent',
        severity: 'CAUTION_SLOWDOWN',
        code: 'caution_intent',
        intentLabel,
        distanceMeters,
        message: culturalManager.getMessage(locale, 'caution_intent'),
      });
      if (state !== 'E_STOP') {
        state = 'CAUTION_SLOWDOWN';
        maxSpeedRatio = Math.min(maxSpeedRatio, 0.25);
      }
    }
  }

  // Fusi Multimodal Real-Time: Suara (EN/ID + QC Dialek Jawa/Sunda/Daerah) + Gerak Tangan + Ekspresi Wajah
  const voiceInput = telemetry?.voice || null;
  const voiceQc = voiceInput
    ? voiceInput.qcWorkerEngine
      ? voiceInput
      : screenVoiceWithQcWorker({
          transcript: voiceInput.transcript || '',
          acoustic: voiceInput.acoustic || {},
          hintLocale: voiceInput.hintLocale || locale,
          strictEnIdOnly: Boolean(voiceInput.strictEnIdOnly),
        })
    : null;

  const handSpeedVal = Math.max(0, Number(telemetry?.handMetrics?.speedNormSec ?? telemetry?.handSpeedNormSec ?? 0));
  const faceStressVal =
    telemetry?.emotion === 'distress' || telemetry?.emotion === 'panic' || telemetry?.emotion === 'fear'
      ? 0.85
      : telemetry?.faceMetrics?.mar >= 0.2
        ? 0.45
        : 0.1;
  const voiceDistressVal = voiceQc ? Number(voiceQc.distressScore || 0) : 0;
  const fusedMultimodalScore = Number(
    (0.50 * voiceDistressVal + 0.28 * Math.min(1, handSpeedVal * 1.4) + 0.22 * faceStressVal).toFixed(4)
  );

  if (voiceQc) {
    if (voiceQc.normalizedIntent === 'EMERGENCY_STOP' || voiceQc.normalizedIntent === 'DISTRESS_HELP') {
      state = 'E_STOP';
      maxSpeedRatio = 0;
      triggers.push({
        code: 'VOICE_EMERGENCY_STOP',
        severity: 'CRITICAL',
        message:
          locale === 'en'
            ? `Emergency voice command detected (${voiceQc.detectedLanguage}/${voiceQc.detectedDialect}): ${voiceQc.canonicalCommandEn}.`
            : `Perintah suara darurat terdeteksi (${voiceQc.detectedLanguage}/${voiceQc.detectedDialect}): ${voiceQc.canonicalCommandId}.`,
      });
    } else if (voiceQc.normalizedIntent === 'CAUTION_SLOW' || fusedMultimodalScore >= 0.56) {
      if (state === 'SAFE') state = 'CAUTION_SLOWDOWN';
      maxSpeedRatio = Math.min(maxSpeedRatio, 0.35);
      triggers.push({
        code: 'MULTIMODAL_VOICE_CAUTION',
        severity: 'HIGH',
        message:
          locale === 'en'
            ? `Multimodal voice + hand/face caution risk (${fusedMultimodalScore}): speed lowered to 35%.`
            : `Risiko fusi suara + tangan/wajah meningkat (${fusedMultimodalScore}): kecepatan diturunkan ke 35%.`,
      });
    }
  }

  const inSafeZone =
    state !== 'E_STOP' &&
    Number.isFinite(distanceMeters) &&
    distanceMeters > thresholds.cautionDistanceMeters &&
    gasPpm < thresholds.maxSafeGasPpm * 0.5;

  return {
    state,
    allowCriticalActions: state !== 'E_STOP',
    inSafeZone,
    maxSpeedRatio,
    standardsApplied: ['ISO/TS 15066', 'IEC 61508'],
    triggers,
    voiceQc,
    multimodalFusion: {
      fusedRiskScore: fusedMultimodalScore,
      handSpeedVal,
      faceStressVal,
      voiceDistressVal,
    },
  };
}
