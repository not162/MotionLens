// Pengelola Biometric Override (Verifikasi Wajah Kamera Lokal + Liveness Aktif + Fallback APD Dual-PIN Supervisor).
// Mendukung state lokal maupun stateless terenkripsi Hybrid PQC melalui PqcStateStore.

import crypto from 'node:crypto';
import {
  exportPublicBundle,
  encryptPqcEnvelope,
  decryptPqcEnvelope,
  signWithMlDsa,
  verifyWithMlDsa,
} from '../crypto/pqcEngine.js';

const LIVENESS_CHALLENGES = ['blink', 'turn_left', 'turn_right'];
const CHALLENGE_TTL_MS = 45 * 1000;
const OVERRIDE_TOKEN_TTL_MS = 60 * 1000;
const FACE_SIMILARITY_THRESHOLD = 0.90;

function cosineSimilarity(vecA, vecB) {
  if (!Array.isArray(vecA) || !Array.isArray(vecB) || vecA.length !== vecB.length || vecA.length === 0) {
    return -1;
  }
  let dot = 0;
  let normA = 0;
  let normB = 0;
  for (let i = 0; i < vecA.length; i += 1) {
    dot += vecA[i] * vecB[i];
    normA += vecA[i] * vecA[i];
    normB += vecB[i] * vecB[i];
  }
  const denom = Math.sqrt(normA) * Math.sqrt(normB);
  return denom > 0 ? dot / denom : -1;
}

function hashPin(pin, saltHex) {
  return crypto.pbkdf2Sync(String(pin), Buffer.from(saltHex, 'hex'), 100000, 32, 'sha512').toString('hex');
}

export class BiometricOverrideManager {
  constructor(identity, storage, pythonBridge, culturalManager, { stateStore = null } = {}) {
    this.identity = identity;
    this.publicBundle = exportPublicBundle(identity);
    this.storage = storage;
    this.pythonBridge = pythonBridge;
    this.culturalManager = culturalManager;
    this.stateStore = stateStore;

    this.challenges = new Map();
    this.enrolledTemplates = new Map();
    this.supervisors = new Map();
  }

  async registerSupervisor(supervisorId, pin) {
    const id = String(supervisorId || '').trim();
    const rawPin = String(pin || '');
    if (!id || rawPin.length < 6) {
      throw new Error('ID supervisor wajib diisi dan PIN minimal 6 karakter.');
    }
    const saltHex = crypto.randomBytes(16).toString('hex');
    const pinHashHex = hashPin(rawPin, saltHex);
    const cred = { saltHex, pinHashHex };

    this.supervisors.set(id, cred);
    if (this.stateStore) {
      await this.stateStore.set('supervisors', id, cred);
    }

    await this.storage.appendEncryptedRecord(
      'data_storage',
      { kind: 'supervisor_credential', supervisorId: id, saltHex, pinHashHex },
      { recordType: 'supervisor_register', actor: id }
    );
    return { supervisorId: id, registered: true };
  }

  async enrollFace(operatorId, framesB64) {
    const id = String(operatorId || '').trim();
    if (!id) {
      throw new Error('operatorId wajib diisi.');
    }
    if (!Array.isArray(framesB64) || framesB64.length < 1) {
      throw new Error('Minimal 1 frame kamera diperlukan untuk pendaftaran wajah.');
    }

    const extraction = await this.pythonBridge.sendCommand({
      command: 'extract_face_embedding',
      framesB64: framesB64.slice(0, 3),
    });

    if (!extraction?.ok || !Array.isArray(extraction.embedding)) {
      throw new Error(extraction?.error || 'Wajah tidak terdeteksi jelas pada frame pendaftaran.');
    }

    const templateEnvelope = encryptPqcEnvelope(
      { operatorId: id, embedding: extraction.embedding, enrolledAt: new Date().toISOString() },
      this.publicBundle,
      this.identity,
      `biometric:face:${id}`
    );

    this.enrolledTemplates.set(id, templateEnvelope);
    if (this.stateStore) {
      await this.stateStore.set('biometric_templates', id, templateEnvelope);
    }

    await this.storage.appendEncryptedRecord(
      'data_storage',
      { kind: 'face_template_pqc', operatorId: id, templateEnvelope },
      { recordType: 'biometric_enroll', actor: id }
    );

    return {
      operatorId: id,
      enrolled: true,
      embeddingDim: extraction.embedding.length,
      encryptedWithPqc: true,
    };
  }

  async issueLivenessChallenge(operatorId) {
    const id = String(operatorId || '').trim();
    if (!id) {
      throw new Error('operatorId wajib diisi.');
    }
    const challengeId = crypto.randomUUID();
    const challengeType = LIVENESS_CHALLENGES[crypto.randomInt(0, LIVENESS_CHALLENGES.length)];
    const expiresAtMs = Date.now() + CHALLENGE_TTL_MS;

    const record = {
      challengeId,
      operatorId: id,
      challengeType,
      expiresAtMs,
      used: false,
    };

    this.challenges.set(challengeId, record);
    if (this.stateStore) {
      await this.stateStore.set('liveness_challenges', challengeId, record, { ttlMs: CHALLENGE_TTL_MS });
    }

    return { challengeId, operatorId: id, challengeType, expiresAtMs };
  }

  async verifyFaceAndIssueOverride({ operatorId, challengeId, framesB64, actionType, safetyStatus, locale = 'id' }) {
    const challenge = this.stateStore
      ? await this.stateStore.get('liveness_challenges', challengeId)
      : this.challenges.get(challengeId);

    if (!challenge || challenge.used || challenge.operatorId !== operatorId || Date.now() > challenge.expiresAtMs) {
      await this.logOverrideDecision(operatorId, 'FACE_LIVENESS', false, 'Tantangan liveness tidak valid atau kedaluwarsa.', locale);
      throw new Error(this.culturalManager.getMessage(locale, 'biometric_denied'));
    }

    challenge.used = true;
    if (this.stateStore) {
      await this.stateStore.set('liveness_challenges', challengeId, challenge, { ttlMs: 5000 });
    }

    const templateEnvelope = this.stateStore
      ? await this.stateStore.get('biometric_templates', operatorId)
      : this.enrolledTemplates.get(operatorId);

    if (!templateEnvelope) {
      await this.logOverrideDecision(operatorId, 'FACE_LIVENESS', false, 'Template wajah operator belum terdaftar.', locale);
      throw new Error(this.culturalManager.getMessage(locale, 'biometric_denied'));
    }

    if (!safetyStatus?.allowCriticalActions) {
      await this.logOverrideDecision(operatorId, 'FACE_LIVENESS', false, 'Ditolak karena kondisi E-Stop aktif.', locale);
      throw new Error(this.culturalManager.getMessage(locale, 'biometric_denied'));
    }

    const verification = await this.pythonBridge.sendCommand({
      command: 'verify_face_liveness',
      challengeType: challenge.challengeType,
      framesB64,
    });

    if (!verification?.ok || !verification.livenessPassed || !Array.isArray(verification.embedding)) {
      await this.logOverrideDecision(
        operatorId,
        'FACE_LIVENESS',
        false,
        verification?.error || 'Liveness aktif atau deteksi wajah gagal.',
        locale
      );
      throw new Error(this.culturalManager.getMessage(locale, 'biometric_denied'));
    }

    const decryptedTemplate = JSON.parse(
      decryptPqcEnvelope(templateEnvelope, this.identity, this.publicBundle).toString('utf8')
    );
    const similarity = cosineSimilarity(decryptedTemplate.embedding, verification.embedding);

    if (similarity < FACE_SIMILARITY_THRESHOLD) {
      await this.logOverrideDecision(
        operatorId,
        'FACE_LIVENESS',
        false,
        `Skor kemiripan wajah (${similarity.toFixed(3)}) di bawah ambang ${FACE_SIMILARITY_THRESHOLD}.`,
        locale
      );
      throw new Error(this.culturalManager.getMessage(locale, 'biometric_denied'));
    }

    const token = this.mintOverrideToken({
      operatorId,
      actionType,
      method: 'FACE_LIVENESS_PQC',
      similarity: Number(similarity.toFixed(4)),
    });

    await this.logOverrideDecision(operatorId, 'FACE_LIVENESS', true, `Disetujui (similarity ${similarity.toFixed(3)})`, locale);
    return {
      granted: true,
      method: 'FACE_LIVENESS_PQC',
      similarity: Number(similarity.toFixed(4)),
      message: this.culturalManager.getMessage(locale, 'override_granted'),
      token,
    };
  }

  async verifyApdFallbackAndIssueOverride({ operatorId, supervisorId, supervisorPin, actionType, safetyStatus, locale = 'id' }) {
    if (!safetyStatus?.inSafeZone) {
      await this.logOverrideDecision(
        operatorId,
        'APD_DUAL_PIN',
        false,
        'Fallback APD ditolak: operator tidak berada di zona aman (jarak <= 2.0m atau E-Stop aktif).',
        locale
      );
      throw new Error(this.culturalManager.getMessage(locale, 'biometric_denied'));
    }

    const cleanSupId = String(supervisorId || '').trim();
    const supervisor = this.stateStore
      ? await this.stateStore.get('supervisors', cleanSupId)
      : this.supervisors.get(cleanSupId);

    if (!supervisor || cleanSupId === String(operatorId)) {
      await this.logOverrideDecision(operatorId, 'APD_DUAL_PIN', false, 'Supervisor tidak terdaftar atau sama dengan operator.', locale);
      throw new Error(this.culturalManager.getMessage(locale, 'biometric_denied'));
    }

    const candidateHash = hashPin(supervisorPin, supervisor.saltHex);
    const match = crypto.timingSafeEqual(
      Buffer.from(candidateHash, 'hex'),
      Buffer.from(supervisor.pinHashHex, 'hex')
    );

    if (!match) {
      await this.logOverrideDecision(operatorId, 'APD_DUAL_PIN', false, 'PIN supervisor salah.', locale);
      throw new Error(this.culturalManager.getMessage(locale, 'biometric_denied'));
    }

    const token = this.mintOverrideToken({
      operatorId,
      supervisorId: cleanSupId,
      actionType,
      method: 'APD_DUAL_SUPERVISOR_PIN',
    });

    await this.logOverrideDecision(
      operatorId,
      'APD_DUAL_PIN',
      true,
      `Fallback APD zona aman disetujui oleh supervisor ${cleanSupId}.`,
      locale
    );
    return {
      granted: true,
      method: 'APD_DUAL_SUPERVISOR_PIN',
      message: this.culturalManager.getMessage(locale, 'biometric_apd_fallback'),
      token,
    };
  }

  mintOverrideToken(claims) {
    const issuedAtMs = Date.now();
    const expiresAtMs = issuedAtMs + OVERRIDE_TOKEN_TTL_MS;
    const payload = {
      tokenId: crypto.randomUUID(),
      issuedAtMs,
      expiresAtMs,
      issuerFingerprint: this.identity.fingerprint,
      ...claims,
    };
    const signatureB64 = signWithMlDsa(
      Buffer.from(JSON.stringify(payload), 'utf8'),
      this.identity.mlDsa.privateKey
    ).toString('base64');
    return { payload, signatureB64 };
  }

  verifyOverrideToken(token, expectedActionType) {
    if (!token?.payload || !token?.signatureB64) return false;
    if (Date.now() > Number(token.payload.expiresAtMs || 0)) return false;
    if (token.payload.issuerFingerprint !== this.identity.fingerprint) return false;
    if (expectedActionType && token.payload.actionType !== expectedActionType) return false;
    return verifyWithMlDsa(
      Buffer.from(JSON.stringify(token.payload), 'utf8'),
      token.signatureB64,
      this.identity.mlDsa.publicKey
    );
  }

  async logOverrideDecision(operatorId, method, granted, detail, locale) {
    await this.storage.appendEncryptedRecord(
      'data_access_log',
      { event: 'BIOMETRIC_OVERRIDE_ATTEMPT', operatorId, method, granted, detail, locale },
      { recordType: 'biometric_access', actor: operatorId }
    );
    await this.storage.appendEncryptedRecord(
      'review_log',
      { event: 'BIOMETRIC_OVERRIDE_REVIEW', operatorId, method, granted, detail, locale },
      { recordType: 'biometric_review', actor: operatorId }
    );
  }
}
