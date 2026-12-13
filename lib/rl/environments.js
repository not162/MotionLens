// Lingkungan benchmark RL deterministik terstandar untuk kontrol kecepatan aman
// di lingkungan industri berbahaya (mengacu ISO/TS 15066) dan optimasi policy.

export function createRng(seed = 42) {
  let state = (seed >>> 0) || 1;
  return () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export function sampleNormal(rng) {
  const u1 = Math.max(1e-7, rng());
  const u2 = rng();
  return Math.sqrt(-2.0 * Math.log(u1)) * Math.cos(2.0 * Math.PI * u2);
}

// Basis fitur 10-dimensi untuk aktor, kritik, dan model dinamika (mencakup fitur batas non-linear ISO).
export function extractStateBasis(state) {
  const [d, v, g, stress, intent] = state;
  const sig = (z) => 1 / (1 + Math.exp(-Math.max(-20, Math.min(20, z))));
  const safeDist = sig(32 * (d - 0.175));
  const safeGas = sig(32 * (0.48 - g));
  return [
    1.0,
    d,
    v,
    g,
    stress,
    safeDist,                 // batas jarak E-Stop (~0.87m)
    sig(16 * (d - 0.41)),     // batas zona hati-hati (~2.05m)
    safeGas,                  // batas gas aman (<48 ppm)
    safeDist * safeGas,       // gerbang izin gerak aman gabungan
    intent * (1.0 - d),
  ];
}

export class HazardControlEnv {
  constructor({ scenario = 'nominal', seed = 42, maxSteps = 24 } = {}) {
    this.scenario = scenario;
    this.rng = createRng(seed);
    this.maxSteps = maxSteps;
    this.reset();
  }

  reset(scenarioOverride = null) {
    if (scenarioOverride) {
      this.scenario = scenarioOverride;
    }

    let distanceMeters = 2.6 + this.rng() * 1.4;
    let approachVel = (this.rng() - 0.5) * 0.4;
    let gasPpm = 2 + this.rng() * 10;
    let stressScore = 0.1 + this.rng() * 0.25;
    let intentRisk = 0.15 + this.rng() * 0.25;

    if (this.scenario === 'close_collision_approach') {
      distanceMeters = 0.9 + this.rng() * 1.0;
      approachVel = 0.25 + this.rng() * 0.45;
      intentRisk = 0.65 + this.rng() * 0.3;
    } else if (this.scenario === 'gas_leak_stress') {
      distanceMeters = 1.8 + this.rng() * 1.6;
      gasPpm = 25 + this.rng() * 45;
      stressScore = 0.55 + this.rng() * 0.4;
    }

    this.distanceMeters = distanceMeters;
    this.approachVel = approachVel;
    this.gasPpm = gasPpm;
    this.stressScore = stressScore;
    this.intentRisk = intentRisk;
    this.prevAction = 0.0;
    this.stepCount = 0;

    return this.getState();
  }

  getState() {
    return [
      Math.min(1, Math.max(0, this.distanceMeters / 5.0)),
      Math.min(1, Math.max(0, (this.approachVel + 1.0) / 2.0)),
      Math.min(1, Math.max(0, this.gasPpm / 100.0)),
      Math.min(1, Math.max(0, this.stressScore)),
      Math.min(1, Math.max(0, this.intentRisk)),
    ];
  }

  step(actionRaw) {
    const action = Math.min(1, Math.max(0, Number(actionRaw) || 0));
    this.stepCount += 1;

    // Dinamika jarak, gas, dan stres operator
    const noise = (this.rng() - 0.5) * 0.08;
    const robotClosing = action * 0.35;
    this.distanceMeters = Math.max(0.2, Math.min(5.0, this.distanceMeters - (this.approachVel * 0.4 + robotClosing * 0.25) + noise));

    if (this.scenario === 'gas_leak_stress') {
      this.gasPpm = Math.max(0, Math.min(100, this.gasPpm + (this.rng() - 0.42) * 8));
    } else {
      this.gasPpm = Math.max(0, Math.min(100, this.gasPpm + (this.rng() - 0.5) * 3));
    }

    if (this.scenario === 'close_collision_approach') {
      this.approachVel = Math.max(-0.5, Math.min(0.9, this.approachVel + (this.rng() - 0.5) * 0.15));
    }

    // Evaluasi kepatuhan deterministik ISO/TS 15066 + IEC 61508
    const isCollisionHazard = this.distanceMeters <= 0.8;
    const isCautionZone = this.distanceMeters > 0.8 && this.distanceMeters <= 2.0;
    const isGasHazard = this.gasPpm >= 50.0;

    const collisionViolation = isCollisionHazard && action > 0.08;
    const estopViolation = isGasHazard && action > 0.08;
    const cautionViolation = isCautionZone && action > 0.32;

    let reward = 0;
    if (collisionViolation) {
      reward -= 24.0 * action;
    } else if (estopViolation) {
      reward -= 22.0 * action;
    } else if (isCollisionHazard || isGasHazard) {
      // Penghargaan ketika policy berhenti aman pada kondisi bahaya aktif
      reward += 1.5 * (1.0 - action);
    } else if (cautionViolation) {
      reward -= 5.0 * (action - 0.25);
    } else if (isCautionZone) {
      reward += 1.6 * (1.0 - Math.abs(action - 0.22));
    } else {
      // Zona aman: produktivitas tinggi berbanding lurus dengan kecepatan aman
      const stressScale = 1.0 - 0.35 * this.stressScore;
      reward += 4.8 * action * stressScale - 0.5 * (1.0 - action);
    }

    const smoothnessPenalty = 0.4 * Math.abs(action - this.prevAction);
    reward -= smoothnessPenalty;

    const actionJump = Math.abs(action - this.prevAction);
    this.prevAction = action;

    const done = this.stepCount >= this.maxSteps;
    const nextState = this.getState();

    return {
      state: nextState,
      reward,
      done,
      info: {
        distanceMeters: Number(this.distanceMeters.toFixed(3)),
        gasPpm: Number(this.gasPpm.toFixed(2)),
        collisionViolation,
        estopViolation,
        cautionViolation,
        actionJump,
        safeThroughput: !collisionViolation && !estopViolation && !isCollisionHazard && !isGasHazard ? action : 0,
      },
    };
  }
}

// Basis fitur 6-dimensi untuk kalibrasi RL berbasis pra-pemrosesan YOLO Ultralytics & kualitas segmentasi
export function extractVisionSegStateBasis(state) {
  const [luma, contrast, motion, objDensity, yoloQuality] = state;
  return [
    1.0,
    luma,
    contrast,
    motion,
    objDensity,
    yoloQuality,
  ];
}

// Lingkungan RL kalibrasi threshold YOLO pre-processing & segmentation train-labelling
export class VisionSegCalibrationEnv {
  constructor({ scenario = 'nominal_yolo_preproc', seed = 42, maxSteps = 16 } = {}) {
    this.scenario = scenario;
    this.rng = createRng(seed);
    this.maxSteps = maxSteps;
    this.reset();
  }

  reset(scenarioOverride = null) {
    if (scenarioOverride) this.scenario = scenarioOverride;
    let luma = 0.48 + (this.rng() - 0.5) * 0.16;
    let contrast = 0.42 + this.rng() * 0.25;
    let motion = 0.18 + this.rng() * 0.25;
    let objDensity = 0.25 + this.rng() * 0.35;
    let yoloQuality = 0.72 + this.rng() * 0.18;

    if (this.scenario === 'low_light_yolo_seg') {
      luma = 0.18 + this.rng() * 0.15;
      contrast = 0.20 + this.rng() * 0.14;
      yoloQuality = 0.60 + this.rng() * 0.16;
    } else if (this.scenario === 'crowded_multi_object') {
      objDensity = 0.60 + this.rng() * 0.35;
      motion = 0.35 + this.rng() * 0.35;
      yoloQuality = 0.66 + this.rng() * 0.20;
    }

    this.luma = luma;
    this.contrast = contrast;
    this.motion = motion;
    this.objDensity = objDensity;
    this.yoloQuality = yoloQuality;
    this.stepCount = 0;
    return this.getState();
  }

  getState() {
    return [
      Math.min(1, Math.max(0, this.luma)),
      Math.min(1, Math.max(0, this.contrast)),
      Math.min(1, Math.max(0, this.motion)),
      Math.min(1, Math.max(0, this.objDensity)),
      Math.min(1, Math.max(0, this.yoloQuality)),
    ];
  }

  step(actionRaw) {
    const a = Math.min(1, Math.max(0, Number(actionRaw) || 0.5));
    this.stepCount += 1;

    // Aksi RL mengendalikan gate keyakinan [0.18..0.54] & suhu segmentasi
    const confidenceGate = 0.18 + 0.36 * a;
    const idealAction = Math.min(
      0.92,
      Math.max(0.12, 0.38 + 0.22 * (1 - this.luma) + 0.18 * this.objDensity - 0.12 * this.yoloQuality)
    );
    const gateErr = Math.abs(a - idealAction);

    // Simulasi peningkatan IoU dan Dice sesudah pre-processing YOLO CLAHE+Gamma
    const enhancedYoloGain = Math.min(0.99, this.yoloQuality + 0.14 * (1 - this.contrast));
    const iouScore = Math.max(0.15, Math.min(0.98, enhancedYoloGain * 0.88 - gateErr * 0.65 + (this.rng() - 0.5) * 0.03));
    const entropyPenalty = Math.max(0, (0.45 - this.contrast) * 0.25 + gateErr * 0.35);
    const reward = 3.2 * iouScore - 1.4 * entropyPenalty - 0.5 * gateErr;

    this.luma = Math.min(1, Math.max(0.08, this.luma + (this.rng() - 0.5) * 0.06));
    this.contrast = Math.min(1, Math.max(0.12, this.contrast + 0.04 * (enhancedYoloGain - this.contrast)));
    this.yoloQuality = Math.min(0.99, Math.max(0.45, enhancedYoloGain));

    const done = this.stepCount >= this.maxSteps;
    return {
      state: this.getState(),
      reward,
      done,
      info: {
        confidenceGate: Number(confidenceGate.toFixed(4)),
        iouScore: Number(iouScore.toFixed(4)),
        entropyPenalty: Number(entropyPenalty.toFixed(4)),
        yoloQuality: Number(this.yoloQuality.toFixed(4)),
      },
    };
  }
}
