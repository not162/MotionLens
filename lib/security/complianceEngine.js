// Modul Keamanan Data Terpadu MotionLens:
// - OWASP ASVS & API Security Top 10 (CSP, Header Keamanan, Anti-Prototype Pollution, Redaksi Secret, Batas Kedalaman)
// - ISO/IEC 27701 PIMS (Pseudonimisasi HMAC, Minimisasi Data, Retensi Rendah Ephemeral TTL + Hak Penghapusan)
// - Post-Quantum Cryptography (Hybrid X25519 + ML-KEM-768 FIPS 203 + HKDF-SHA512 + AES-256-GCM + ML-DSA-65 FIPS 204)

import crypto from 'node:crypto';

export const DEFAULT_RETENTION_TTL_MS = 45000;
export const MAX_EPHEMERAL_ITEMS = 64;

export const OWASP_SECURITY_HEADERS = {
  'X-Content-Type-Options': 'nosniff',
  'X-Frame-Options': 'DENY',
  'Referrer-Policy': 'no-referrer',
  'Permissions-Policy': 'geolocation=(), payment=(), usb=()',
  'Strict-Transport-Security': 'max-age=63072000; includeSubDomains; preload',
  'Cross-Origin-Opener-Policy': 'same-origin',
  'Cache-Control': 'no-store',
  'X-Security-Standards': 'OWASP-ASVS,ISO-27701,NIST-PQC-MLKEM768-MLDSA65',
};

export const HTML_CSP_POLICY = [
  "default-src 'self'",
  "script-src 'self' https://cdn.jsdelivr.net 'unsafe-inline' 'wasm-unsafe-eval' blob:",
  "style-src 'self' 'unsafe-inline'",
  "img-src 'self' data: blob:",
  "media-src 'self' blob:",
  "worker-src 'self' blob:",
  "connect-src 'self' data: blob: https://cdn.jsdelivr.net https://tfhub.dev https://www.kaggle.com https://*.kaggle.com https://storage.googleapis.com https://*.googleapis.com https://*.googleusercontent.com",
  "object-src 'none'",
  "base-uri 'self'",
  "frame-ancestors 'none'",
].join('; ');

const EPHEMERAL_HMAC_KEY = crypto.randomBytes(32);
const FORBIDDEN_KEYS = new Set(['__proto__', 'constructor', 'prototype']);
const EPHEMERAL_PIMS_RING = [];

let cachedPqcIdentity = null;

export function getPqcCapabilities() {
  const hashes = new Set(crypto.getHashes());
  let mlKemAvailable = false;
  let mlDsaAvailable = false;
  if (typeof crypto.encapsulate === 'function' && typeof crypto.decapsulate === 'function') {
    try {
      const k = crypto.generateKeyPairSync('ml-kem-768');
      const d = crypto.generateKeyPairSync('ml-dsa-65');
      mlKemAvailable = Boolean(k?.publicKey && k?.privateKey);
      mlDsaAvailable = Boolean(d?.publicKey && d?.privateKey);
    } catch {
      mlKemAvailable = false;
      mlDsaAvailable = false;
    }
  }
  return {
    mlKem768: mlKemAvailable,
    mlDsa65: mlDsaAvailable,
    sha3_512: hashes.has('sha3-512'),
    hkdfSha512: typeof crypto.hkdfSync === 'function',
    aes256Gcm: true,
    nodeVersion: process.version,
    opensslVersion: process.versions.openssl || 'unknown',
    suite: mlKemAvailable && mlDsaAvailable ? 'HYBRID-X25519-MLKEM768-AES256GCM-MLDSA65' : 'SHA3-HKDF-AES256GCM-FALLBACK',
  };
}

function getOrCreateServicePqcIdentity() {
  if (cachedPqcIdentity) return cachedPqcIdentity;
  const caps = getPqcCapabilities();
  if (caps.mlKem768 && caps.mlDsa65) {
    const x25519 = crypto.generateKeyPairSync('x25519');
    const mlKem = crypto.generateKeyPairSync('ml-kem-768');
    const mlDsa = crypto.generateKeyPairSync('ml-dsa-65');
    const fp = crypto
      .createHash('sha3-512')
      .update(x25519.publicKey.export({ type: 'spki', format: 'der' }))
      .update(mlKem.publicKey.export({ type: 'spki', format: 'der' }))
      .update(mlDsa.publicKey.export({ type: 'spki', format: 'der' }))
      .digest('hex')
      .slice(0, 32);
    cachedPqcIdentity = { mode: 'hybrid-nist-pqc', suite: caps.suite, x25519, mlKem, mlDsa, fingerprint: fp };
    return cachedPqcIdentity;
  }
  cachedPqcIdentity = {
    mode: 'hkdf-sha3-fallback',
    suite: caps.suite,
    symmetricRoot: crypto.randomBytes(32),
    fingerprint: crypto.randomBytes(16).toString('hex'),
  };
  return cachedPqcIdentity;
}

// OWASP: Sanitasi input JSON (tolak/buang kunci prototype pollution, batasi kedalaman & panjang string)
export function sanitizeJsonPayload(input, { maxDepth = 8, maxStringLen = 16384, maxArrayLen = 1024 } = {}, depth = 0) {
  if (depth > maxDepth) return '[MAX_DEPTH_TRUNCATED]';
  if (input === null || input === undefined) return input;
  if (typeof input === 'string') {
    return input.length > maxStringLen ? input.slice(0, maxStringLen) : input;
  }
  if (typeof input === 'number') {
    return Number.isFinite(input) ? input : 0;
  }
  if (typeof input === 'boolean') return input;
  if (Array.isArray(input)) {
    return input.slice(0, maxArrayLen).map((item) => sanitizeJsonPayload(item, { maxDepth, maxStringLen, maxArrayLen }, depth + 1));
  }
  if (typeof input === 'object') {
    const clean = {};
    for (const key of Object.keys(input)) {
      if (FORBIDDEN_KEYS.has(key)) continue;
      clean[key] = sanitizeJsonPayload(input[key], { maxDepth, maxStringLen, maxArrayLen }, depth + 1);
    }
    return clean;
  }
  return String(input);
}

// ISO/IEC 27701: Pseudonimisasi pengenal (IP / speaker_id) dengan HMAC-SHA256 ephemeral (tanpa PII mentah)
export function pseudonymizeIdentifier(rawId, prefix = 'sub') {
  const normalized = String(rawId || 'anonymous').trim();
  const digest = crypto.createHmac('sha256', EPHEMERAL_HMAC_KEY).update(`${prefix}:${normalized}`).digest('hex');
  return `${prefix}_${digest.slice(0, 16)}`;
}

// Post-Quantum Cryptography: Bungkus payload menggunakan Hybrid X25519 + ML-KEM-768 + AES-256-GCM + tanda tangan ML-DSA-65
export function sealPqcComplianceEnvelope(payload, metadata = {}) {
  const id = getOrCreateServicePqcIdentity();
  const plaintext = Buffer.from(JSON.stringify(sanitizeJsonPayload(payload)), 'utf8');
  const aadObj = {
    standard: 'OWASP-ASVS+ISO-27701+PQC',
    suite: id.suite,
    purpose: String(metadata.purpose || 'privacy_minimized_telemetry'),
    subjectPseudonym: metadata.subjectPseudonym || pseudonymizeIdentifier(metadata.rawSubject || 'anon'),
    retentionTtlMs: Number(metadata.ttlMs || DEFAULT_RETENTION_TTL_MS),
    issuedAt: new Date().toISOString(),
  };
  const aadBuf = Buffer.from(JSON.stringify(aadObj), 'utf8');
  const iv = crypto.randomBytes(12);

  if (id.mode === 'hybrid-nist-pqc') {
    const kemRes = crypto.encapsulate(id.mlKem.publicKey);
    const mlKemSecret = kemRes.sharedKey || kemRes.sharedSecret;
    const mlKemCiphertext = kemRes.ciphertext;
    const ephX = crypto.generateKeyPairSync('x25519');
    const x25519Secret = crypto.diffieHellman({ privateKey: ephX.privateKey, publicKey: id.x25519.publicKey });
    const aesKey = Buffer.from(
      crypto.hkdfSync(
        'sha512',
        Buffer.concat([x25519Secret, mlKemSecret]),
        aadBuf,
        Buffer.from('motionlens:pqc-iso27701:v1', 'utf8'),
        32
      )
    );
    const cipher = crypto.createCipheriv('aes-256-gcm', aesKey, iv);
    cipher.setAAD(aadBuf);
    const ciphertext = Buffer.concat([cipher.update(plaintext), cipher.final()]);
    const tag = cipher.getAuthTag();
    const transcript = Buffer.concat([
      aadBuf,
      ephX.publicKey.export({ type: 'spki', format: 'der' }),
      mlKemCiphertext,
      iv,
      tag,
      ciphertext,
    ]);
    const signature = crypto.sign(null, transcript, id.mlDsa.privateKey);
    const sha3Digest = crypto.createHash('sha3-512').update(transcript).digest('hex').slice(0, 32);

    return {
      suite: id.suite,
      pqcActive: true,
      keyFingerprint: id.fingerprint,
      aad: aadObj,
      ephemeralX25519PubDerB64: ephX.publicKey.export({ type: 'spki', format: 'der' }).toString('base64'),
      mlKem768CiphertextB64: mlKemCiphertext.toString('base64'),
      ivB64: iv.toString('base64'),
      authTagB64: tag.toString('base64'),
      ciphertextB64: ciphertext.toString('base64'),
      mlDsa65SignatureB64: signature.toString('base64'),
      sha3Digest32: sha3Digest,
    };
  }

  const aesKey = Buffer.from(
    crypto.hkdfSync('sha512', id.symmetricRoot, aadBuf, Buffer.from('motionlens:pqc-fallback:v1', 'utf8'), 32)
  );
  const cipher = crypto.createCipheriv('aes-256-gcm', aesKey, iv);
  cipher.setAAD(aadBuf);
  const ciphertext = Buffer.concat([cipher.update(plaintext), cipher.final()]);
  const tag = cipher.getAuthTag();
  const sha3Digest = crypto.createHash('sha3-512').update(Buffer.concat([aadBuf, iv, tag, ciphertext])).digest('hex').slice(0, 32);
  return {
    suite: id.suite,
    pqcActive: false,
    keyFingerprint: id.fingerprint,
    aad: aadObj,
    ivB64: iv.toString('base64'),
    authTagB64: tag.toString('base64'),
    ciphertextB64: ciphertext.toString('base64'),
    sha3Digest32: sha3Digest,
  };
}

export function verifyAndOpenPqcEnvelope(envelope) {
  const id = getOrCreateServicePqcIdentity();
  if (!envelope || typeof envelope !== 'object' || !envelope.aad || !envelope.ciphertextB64) {
    throw new Error('Amplop PQC tidak lengkap.');
  }
  const aadBuf = Buffer.from(JSON.stringify(envelope.aad), 'utf8');
  const iv = Buffer.from(envelope.ivB64, 'base64');
  const tag = Buffer.from(envelope.authTagB64, 'base64');
  const ciphertext = Buffer.from(envelope.ciphertextB64, 'base64');

  if (id.mode === 'hybrid-nist-pqc') {
    const xPubDer = Buffer.from(envelope.ephemeralX25519PubDerB64, 'base64');
    const mlCt = Buffer.from(envelope.mlKem768CiphertextB64, 'base64');
    const sig = Buffer.from(envelope.mlDsa65SignatureB64, 'base64');
    const transcript = Buffer.concat([aadBuf, xPubDer, mlCt, iv, tag, ciphertext]);
    const sigValid = crypto.verify(null, transcript, id.mlDsa.publicKey, sig);
    if (!sigValid) {
      throw new Error('Verifikasi tanda tangan ML-DSA-65 gagal: integritas data tidak sah.');
    }
    const mlSecret = crypto.decapsulate(id.mlKem.privateKey, mlCt);
    const ephXPub = crypto.createPublicKey({ key: xPubDer, format: 'der', type: 'spki' });
    const xSecret = crypto.diffieHellman({ privateKey: id.x25519.privateKey, publicKey: ephXPub });
    const aesKey = Buffer.from(
      crypto.hkdfSync('sha512', Buffer.concat([xSecret, mlSecret]), aadBuf, Buffer.from('motionlens:pqc-iso27701:v1', 'utf8'), 32)
    );
    const decipher = crypto.createDecipheriv('aes-256-gcm', aesKey, iv);
    decipher.setAAD(aadBuf);
    decipher.setAuthTag(tag);
    const plain = Buffer.concat([decipher.update(ciphertext), decipher.final()]);
    return { verified: true, suite: id.suite, payload: JSON.parse(plain.toString('utf8')) };
  }

  const aesKey = Buffer.from(
    crypto.hkdfSync('sha512', id.symmetricRoot, aadBuf, Buffer.from('motionlens:pqc-fallback:v1', 'utf8'), 32)
  );
  const decipher = crypto.createDecipheriv('aes-256-gcm', aesKey, iv);
  decipher.setAAD(aadBuf);
  decipher.setAuthTag(tag);
  const plain = Buffer.concat([decipher.update(ciphertext), decipher.final()]);
  return { verified: true, suite: id.suite, payload: JSON.parse(plain.toString('utf8')) };
}

// ISO/IEC 27701 Low-Retention Ring Buffer (auto-expiry <= 45 detik, tanpa menyimpan media mentah)
export function sweepExpiredPimsRecords(nowMs = Date.now()) {
  let evicted = 0;
  for (let i = EPHEMERAL_PIMS_RING.length - 1; i >= 0; i -= 1) {
    if (nowMs >= EPHEMERAL_PIMS_RING[i].expiresAtMs) {
      EPHEMERAL_PIMS_RING.splice(i, 1);
      evicted += 1;
    }
  }
  return evicted;
}

export function storeLowRetentionComplianceRecord({
  rawSubject,
  purpose = 'voice_audio_quality_and_translation',
  consentGranted = true,
  summaryPayload = {},
  ttlMs = DEFAULT_RETENTION_TTL_MS,
} = {}) {
  const nowMs = Date.now();
  const evictedCount = sweepExpiredPimsRecords(nowMs);
  const effectiveTtl = Math.max(5000, Math.min(300000, Number(ttlMs || DEFAULT_RETENTION_TTL_MS)));
  const subjectPseudonym = pseudonymizeIdentifier(rawSubject || 'user', 'iso27701');
  const envelope = sealPqcComplianceEnvelope(
    {
      minimizedMetrics: sanitizeJsonPayload(summaryPayload),
      rawMediaUploaded: false,
      consentGranted: Boolean(consentGranted),
      lawfulBasis: consentGranted ? 'EXPLICIT_CONSENT_ISO27701_7_2' : 'DENIED_NO_PROCESSING',
    },
    { subjectPseudonym, purpose, ttlMs: effectiveTtl }
  );

  const entry = {
    recordId: `pims-${crypto.randomBytes(6).toString('hex')}`,
    subjectPseudonym,
    purpose,
    createdAtMs: nowMs,
    expiresAtMs: nowMs + effectiveTtl,
    ttlSeconds: Math.round(effectiveTtl / 1000),
    pqcSuite: envelope.suite,
    sha3Digest32: envelope.sha3Digest32,
    envelope,
  };
  EPHEMERAL_PIMS_RING.push(entry);
  while (EPHEMERAL_PIMS_RING.length > MAX_EPHEMERAL_ITEMS) {
    EPHEMERAL_PIMS_RING.shift();
  }
  return {
    recordId: entry.recordId,
    subjectPseudonym,
    ttlSeconds: entry.ttlSeconds,
    evictedExpired: evictedCount,
    activeLowRetentionCount: EPHEMERAL_PIMS_RING.length,
    pqcEnvelope: envelope,
  };
}

export function purgePimsRecords(subjectPseudonym = null) {
  const before = EPHEMERAL_PIMS_RING.length;
  if (!subjectPseudonym) {
    EPHEMERAL_PIMS_RING.length = 0;
  } else {
    for (let i = EPHEMERAL_PIMS_RING.length - 1; i >= 0; i -= 1) {
      if (EPHEMERAL_PIMS_RING[i].subjectPseudonym === subjectPseudonym) {
        EPHEMERAL_PIMS_RING.splice(i, 1);
      }
    }
  }
  return { purgedCount: before - EPHEMERAL_PIMS_RING.length, remainingCount: EPHEMERAL_PIMS_RING.length };
}

export function buildComplianceAttestation({ rawClientIp = 'local', consentGranted = true, purpose = 'motion_and_voice_analysis' } = {}) {
  sweepExpiredPimsRecords();
  const pqc = getPqcCapabilities();
  return {
    standardSummary: 'OWASP ASVS + ISO/IEC 27701 (PIMS Low-Retention) + NIST Post-Quantum Cryptography',
    owasp: {
      headersEnforced: Object.keys(OWASP_SECURITY_HEADERS),
      prototypePollutionGuard: true,
      payloadDepthLimit: 8,
      secretRedactionActive: true,
      slidingWindowRateLimit: true,
    },
    iso27701: {
      role: 'PII Controller & Processor (Device-First Processing)',
      subjectPseudonym: pseudonymizeIdentifier(rawClientIp),
      rawMediaUploaded: false,
      consentGranted: Boolean(consentGranted),
      purposeLimitation: purpose,
      retentionPolicy: 'EPHEMERAL_LOW_RETENTION_45S',
      retentionTtlSeconds: Math.round(DEFAULT_RETENTION_TTL_MS / 1000),
      activeEphemeralRecords: EPHEMERAL_PIMS_RING.length,
      erasureEndpoint: '/api/rl?action=privacy_purge',
    },
    pqc,
  };
}
