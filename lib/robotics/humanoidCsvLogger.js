// Modul Pencatat Dataset CSV Multimodal Real-Time untuk Pelatihan Robotika Humanoid
// Menyimpan sinkronisasi capture wajah (EAR/MAR/ekspresi), tangan & jari, pola gerakan,
// serta suara real-time terfilter QC (EN/ID/Jawa/Sunda/dialek) ke format CSV RFC 4180.

function clamp(v, lo, hi) {
  return Math.max(lo, Math.min(hi, v));
}

function roundDp(v, dp = 4) {
  const f = 10 ** dp;
  return Math.round(v * f) / f;
}

const MAX_HUMANOID_ROWS = 512;

export const HUMANOID_CSV_HEADERS = [
  'timestamp_ms',
  'source_app',
  'capture_origin',
  'face_expression',
  'face_ear',
  'face_mar',
  'face_nose_x',
  'face_nose_y',
  'face_centered',
  'hand_count',
  'hand_speed_norm_s',
  'hand_extended_fingers',
  'hand_finger_mask',
  'hand_posture',
  'gesture_pattern',
  'motion_intensity_pct',
  'object_count',
  'unique_classes',
  'voice_language',
  'voice_dialect',
  'voice_qc_status',
  'voice_intent',
  'voice_distress',
  'voice_snr_db',
  'voice_transcript',
  'hazard_state',
  'target_arm_speed_scale',
  'target_gripper_compliance',
  'target_head_yaw_norm',
];

const HUMANOID_CAPTURE_STATE = {
  rows: [],
  totalRecorded: 0,
  realtimeCount: 0,
  anchorSeeded: false,
};

const ANCHOR_HUMANOID_CAPTURES = [
  {
    sourceApp: 'motionlens',
    captureOrigin: 'anchor_demo',
    faceMetrics: { expression: 'tenang / fokus', ear: 0.31, mar: 0.04, noseX: 0.50, noseY: 0.44, noseCentered: true },
    handMetrics: { handCount: 1, speedNormSec: 0.09, extendedFingers: 5, fingerMask: '11111', posture: 'terbuka (5 jari)' },
    gesturePattern: 'palm_open_ready',
    motionIntensityPct: 12.4,
    objectCount: 2,
    classes: ['person', 'bottle'],
    voiceMetrics: { language: 'id', dialect: 'indonesia-baku', qcStatus: 'ACCEPTED_CANONICAL', intent: 'SAFE_RESUME', distressScore: 0.08, snrDb: 24, transcript: 'aman lanjutkan pekerjaan mesin baik siap' },
    hazardState: 'NOMINAL',
  },
  {
    sourceApp: 'hazard-bot',
    captureOrigin: 'anchor_demo',
    faceMetrics: { expression: 'terkejut / bicara', ear: 0.38, mar: 0.24, noseX: 0.47, noseY: 0.42, noseCentered: true },
    handMetrics: { handCount: 2, speedNormSec: 0.42, extendedFingers: 5, fingerMask: '11111', posture: 'dua tangan terbuka' },
    gesturePattern: 'rapid_wave_emergency',
    motionIntensityPct: 48.6,
    objectCount: 2,
    classes: ['person', 'cell phone'],
    voiceMetrics: { language: 'en', dialect: 'english-standard', qcStatus: 'ACCEPTED_CANONICAL', intent: 'EMERGENCY_STOP', distressScore: 0.96, snrDb: 21, transcript: 'emergency stop robot immediately' },
    hazardState: 'E_STOP',
  },
  {
    sourceApp: 'hazard-bot',
    captureOrigin: 'anchor_demo',
    faceMetrics: { expression: 'waspada / datar', ear: 0.27, mar: 0.07, noseX: 0.58, noseY: 0.46, noseCentered: true },
    handMetrics: { handCount: 1, speedNormSec: 0.21, extendedFingers: 2, fingerMask: '01100', posture: 'menunjuk / damai' },
    gesturePattern: 'caution_point_slow',
    motionIntensityPct: 24.2,
    objectCount: 1,
    classes: ['person'],
    voiceMetrics: { language: 'jv', dialect: 'jv-ngoko', qcStatus: 'SCREENED_JV_NGOKO', intent: 'CAUTION_SLOW', distressScore: 0.56, snrDb: 19, transcript: 'alon alon sek mengko kowe kesandung' },
    hazardState: 'CAUTION_SLOWDOWN',
  },
  {
    sourceApp: 'motionlens',
    captureOrigin: 'anchor_demo',
    faceMetrics: { expression: 'tersenyum / waspada', ear: 0.29, mar: 0.14, noseX: 0.43, noseY: 0.45, noseCentered: true },
    handMetrics: { handCount: 1, speedNormSec: 0.35, extendedFingers: 0, fingerMask: '00000', posture: 'mengepal' },
    gesturePattern: 'fist_halt_dialect',
    motionIntensityPct: 39.0,
    objectCount: 3,
    classes: ['person', 'cup', 'laptop'],
    voiceMetrics: { language: 'su', dialect: 'su-loma', qcStatus: 'SCREENED_SU_LOMA', intent: 'EMERGENCY_STOP', distressScore: 0.96, snrDb: 18, transcript: 'eureun ulah maju entong deukeut mesin' },
    hazardState: 'E_STOP',
  },
];

function escapeCsvCell(val) {
  if (typeof val === 'number') {
    return Number.isFinite(val) ? String(val) : '';
  }
  const s = val === null || val === undefined ? '' : String(val);
  // Mencegah rumus CSV injection pada teks non-numerik saat dibuka di Excel/Sheets
  const isPlainNumber = /^-?\d+(?:\.\d+)?$/.test(s);
  const sanitized = !isPlainNumber && /^[=+\-@]/.test(s) ? `'${s}` : s;
  if (/[",\r\n]/.test(sanitized)) {
    return `"${sanitized.replace(/"/g, '""')}"`;
  }
  return sanitized;
}

function deriveHumanoidControlTargets({
  hazardState = 'NOMINAL',
  handMetrics = {},
  faceMetrics = {},
  voiceMetrics = {},
  classes = [],
}) {
  const normalizedState = String(hazardState || 'NOMINAL').toUpperCase();
  const handSpeed = Math.max(0, Number(handMetrics.speedNormSec ?? handMetrics.handSpeedNormSec ?? 0));
  const distress = clamp(Number(voiceMetrics.distressScore ?? 0), 0, 1);
  const noseX = clamp(Number(faceMetrics.noseX ?? 0.5), 0, 1);

  let armSpeedScale = 0.88 - clamp(handSpeed * 0.65, 0, 0.4) - distress * 0.35;
  if (normalizedState === 'E_STOP') {
    armSpeedScale = 0.0;
  } else if (normalizedState === 'CAUTION_SLOWDOWN') {
    armSpeedScale = clamp(armSpeedScale, 0.18, 0.48);
  } else {
    armSpeedScale = clamp(armSpeedScale, 0.45, 1.0);
  }

  const hasHumanOrFruit =
    classes.some((c) => ['person', 'human', 'apple', 'orange', 'banana'].includes(String(c).toLowerCase())) ||
    Number(handMetrics.handCount || 0) > 0;
  const gripperCompliance = clamp(
    (hasHumanOrFruit ? 0.68 : 0.38) + distress * 0.28 + (normalizedState === 'E_STOP' ? 0.12 : 0),
    0.15,
    1.0
  );

  // Target head yaw robot mengikuti posisi wajah manusia relatif ke tengah frame
  const headYawNorm = clamp((noseX - 0.5) * 2.0, -1, 1);

  return {
    armSpeedScale: roundDp(armSpeedScale, 4),
    gripperCompliance: roundDp(gripperCompliance, 4),
    headYawNorm: roundDp(headYawNorm, 4),
  };
}

function ensureAnchorsSeeded() {
  if (!HUMANOID_CAPTURE_STATE.anchorSeeded && HUMANOID_CAPTURE_STATE.rows.length === 0) {
    HUMANOID_CAPTURE_STATE.anchorSeeded = true;
    for (const anchor of ANCHOR_HUMANOID_CAPTURES) {
      recordHumanoidCapture(anchor);
    }
  }
}

export function resetHumanoidCaptureForTest({ seedAnchors = false } = {}) {
  HUMANOID_CAPTURE_STATE.rows.length = 0;
  HUMANOID_CAPTURE_STATE.totalRecorded = 0;
  HUMANOID_CAPTURE_STATE.realtimeCount = 0;
  HUMANOID_CAPTURE_STATE.anchorSeeded = !seedAnchors;
  if (seedAnchors) {
    ensureAnchorsSeeded();
  }
}

export function recordHumanoidCapture(input = {}) {
  if (!HUMANOID_CAPTURE_STATE.anchorSeeded && input.captureOrigin !== 'anchor_demo') {
    ensureAnchorsSeeded();
  }

  const face = input.faceMetrics || {};
  const hand = input.handMetrics || {};
  const voice = input.voiceMetrics || {};
  const classes = Array.isArray(input.classes) ? input.classes : [];
  const origin = input.captureOrigin || 'realtime_capture';
  const hazardState = String(input.hazardState || (voice.distressScore >= 0.85 ? 'E_STOP' : 'NOMINAL')).toUpperCase();

  const targets = deriveHumanoidControlTargets({
    hazardState,
    handMetrics: hand,
    faceMetrics: face,
    voiceMetrics: voice,
    classes,
  });

  const row = {
    timestamp_ms: Number(input.timestampMs || Date.now()),
    source_app: String(input.sourceApp || 'motionlens'),
    capture_origin: origin,
    face_expression: String(face.expression || 'netral'),
    face_ear: roundDp(clamp(Number(face.ear ?? 0.28), 0, 1), 4),
    face_mar: roundDp(clamp(Number(face.mar ?? 0.05), 0, 1), 4),
    face_nose_x: roundDp(clamp(Number(face.noseX ?? 0.5), 0, 1), 4),
    face_nose_y: roundDp(clamp(Number(face.noseY ?? 0.5), 0, 1), 4),
    face_centered: Boolean(face.noseCentered ?? true),
    hand_count: Math.max(0, Math.round(Number(hand.handCount ?? 0))),
    hand_speed_norm_s: roundDp(Math.max(0, Number(hand.speedNormSec ?? hand.handSpeedNormSec ?? 0)), 4),
    hand_extended_fingers: Math.max(0, Math.min(10, Math.round(Number(hand.extendedFingers ?? 0)))),
    hand_finger_mask: String(hand.fingerMask || '00000'),
    hand_posture: String(hand.posture || 'tidak_terdeteksi'),
    gesture_pattern: String(input.gesturePattern || 'nominal_motion'),
    motion_intensity_pct: roundDp(clamp(Number(input.motionIntensityPct ?? 0), 0, 100), 2),
    object_count: Math.max(0, Math.round(Number(input.objectCount ?? classes.length))),
    unique_classes: classes.join('|'),
    voice_language: String(voice.detectedLanguage || voice.language || 'silent'),
    voice_dialect: String(voice.detectedDialect || voice.dialect || 'none'),
    voice_qc_status: String(voice.qcStatus || 'SILENT_FRAME'),
    voice_intent: String(voice.normalizedIntent || voice.intent || 'SILENT_FRAME'),
    voice_distress: roundDp(clamp(Number(voice.distressScore ?? 0), 0, 1), 4),
    voice_snr_db: roundDp(Number(voice.signal?.snrDb ?? voice.snrDb ?? 0), 2),
    voice_transcript: String(voice.transcript || '').slice(0, 180),
    hazard_state: hazardState,
    target_arm_speed_scale: targets.armSpeedScale,
    target_gripper_compliance: targets.gripperCompliance,
    target_head_yaw_norm: targets.headYawNorm,
  };

  HUMANOID_CAPTURE_STATE.rows.push(row);
  if (HUMANOID_CAPTURE_STATE.rows.length > MAX_HUMANOID_ROWS) {
    HUMANOID_CAPTURE_STATE.rows.shift();
  }
  HUMANOID_CAPTURE_STATE.totalRecorded += 1;
  if (origin === 'realtime_capture') {
    HUMANOID_CAPTURE_STATE.realtimeCount += 1;
  }
  return row;
}

export function getHumanoidCaptureRows({ limit = 250 } = {}) {
  ensureAnchorsSeeded();
  const safeLimit = Math.max(1, Math.min(MAX_HUMANOID_ROWS, Number(limit) || 250));
  return HUMANOID_CAPTURE_STATE.rows.slice(-safeLimit);
}

export function getHumanoidCsvStats() {
  ensureAnchorsSeeded();
  return {
    rowCount: HUMANOID_CAPTURE_STATE.rows.length,
    totalRecorded: HUMANOID_CAPTURE_STATE.totalRecorded,
    realtimeCount: HUMANOID_CAPTURE_STATE.realtimeCount,
    headers: HUMANOID_CSV_HEADERS,
    latestRow: HUMANOID_CAPTURE_STATE.rows[HUMANOID_CAPTURE_STATE.rows.length - 1] || null,
  };
}

export function exportHumanoidTrainingCsv({ limit = 512 } = {}) {
  const rows = getHumanoidCaptureRows({ limit });
  const lines = [HUMANOID_CSV_HEADERS.join(',')];
  for (const row of rows) {
    const cells = HUMANOID_CSV_HEADERS.map((col) => escapeCsvCell(row[col]));
    lines.push(cells.join(','));
  }
  return `${lines.join('\n')}\n`;
}
