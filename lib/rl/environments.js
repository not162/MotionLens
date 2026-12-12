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
