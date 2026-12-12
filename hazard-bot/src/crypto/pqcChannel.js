// Saluran komunikasi terenkripsi pasca-kuantum (Hybrid X25519 + ML-KEM-768 + ML-DSA-65 + AES-256-GCM)
// dengan perlindungan anti-replay (sequence number monoton), masa berlaku sesi terbatas,
// serta dukungan persistensi sesi terenkripsi PQC lintas instance serverless.

import crypto from 'node:crypto';
import {
  PQC_SUITE_ID,
  importPublicBundle,
  exportPublicBundle,
  signWithMlDsa,
  verifyWithMlDsa,
} from './pqcEngine.js';

const CHANNEL_INFO_C2S = Buffer.from('hazard-bot:channel:c2s:v1', 'utf8');
const CHANNEL_INFO_S2C = Buffer.from('hazard-bot:channel:s2c:v1', 'utf8');
const DEFAULT_SESSION_TTL_MS = 15 * 60 * 1000;

function deriveSessionKeys(x25519Secret, mlKemSecret, salt, sessionId) {
  const ikm = Buffer.concat([x25519Secret, mlKemSecret]);
  const sessionBytes = Buffer.from(sessionId, 'utf8');
  const c2sKey = Buffer.from(
    crypto.hkdfSync('sha512', ikm, salt, Buffer.concat([CHANNEL_INFO_C2S, sessionBytes]), 32)
  );
  const s2cKey = Buffer.from(
    crypto.hkdfSync('sha512', ikm, salt, Buffer.concat([CHANNEL_INFO_S2C, sessionBytes]), 32)
  );
  return { c2sKey, s2cKey };
}

function encryptFrame(aesKey, sessionId, direction, seq, payload, mlDsaPrivateKey) {
  const iv = crypto.randomBytes(12);
  const aad = Buffer.from(
    JSON.stringify({ suite: PQC_SUITE_ID, sessionId, direction, seq }),
    'utf8'
  );
  const plaintext = Buffer.from(
    typeof payload === 'string' ? payload : JSON.stringify(payload),
    'utf8'
  );

  const cipher = crypto.createCipheriv('aes-256-gcm', aesKey, iv);
  cipher.setAAD(aad);
  const ciphertext = Buffer.concat([cipher.update(plaintext), cipher.final()]);
  const authTag = cipher.getAuthTag();

  const frameCore = {
    suite: PQC_SUITE_ID,
    sessionId,
    direction,
    seq,
    ivB64: iv.toString('base64'),
    authTagB64: authTag.toString('base64'),
    ciphertextB64: ciphertext.toString('base64'),
  };

  const signature = signWithMlDsa(Buffer.from(JSON.stringify(frameCore), 'utf8'), mlDsaPrivateKey);
  return {
    ...frameCore,
    signatureB64: signature.toString('base64'),
  };
}

function decryptFrame(aesKey, frame, expectedSessionId, expectedDirection, expectedSeq, peerMlDsaPublicKey) {
  if (!frame || frame.suite !== PQC_SUITE_ID) {
    throw new Error('Suite kriptografi saluran tidak valid.');
  }
  if (frame.sessionId !== expectedSessionId) {
    throw new Error('ID sesi saluran tidak cocok.');
  }
  if (frame.direction !== expectedDirection) {
    throw new Error('Arah frame saluran tidak valid.');
  }
  if (frame.seq !== expectedSeq) {
    throw new Error(`Urutan frame tidak valid (harapan ${expectedSeq}, diterima ${frame.seq}): potensi replay.`);
  }

  const { signatureB64, ...frameCore } = frame;
  if (!signatureB64) {
    throw new Error('Frame saluran tidak memiliki tanda tangan ML-DSA-65.');
  }
  const sigValid = verifyWithMlDsa(
    Buffer.from(JSON.stringify(frameCore), 'utf8'),
    signatureB64,
    peerMlDsaPublicKey
  );
  if (!sigValid) {
    throw new Error('Tanda tangan ML-DSA-65 frame saluran gagal diverifikasi.');
  }

  const aad = Buffer.from(
    JSON.stringify({
      suite: PQC_SUITE_ID,
      sessionId: expectedSessionId,
      direction: expectedDirection,
      seq: expectedSeq,
    }),
    'utf8'
  );
  const decipher = crypto.createDecipheriv(
    'aes-256-gcm',
    aesKey,
    Buffer.from(frame.ivB64, 'base64')
  );
  decipher.setAAD(aad);
  decipher.setAuthTag(Buffer.from(frame.authTagB64, 'base64'));

  const plainBuf = Buffer.concat([
    decipher.update(Buffer.from(frame.ciphertextB64, 'base64')),
    decipher.final(),
  ]);
  return JSON.parse(plainBuf.toString('utf8'));
}

// Klien menginisiasi handshake saluran terenkripsi Hybrid PQC ke server.
export function createClientChannelSession(clientIdentity, serverPublicBundle, { ttlMs = DEFAULT_SESSION_TTL_MS } = {}) {
  const serverPub = serverPublicBundle.x25519PublicKey
    ? serverPublicBundle
    : importPublicBundle(serverPublicBundle);

  const sessionId = crypto.randomUUID();
  const ephemeralX25519 = crypto.generateKeyPairSync('x25519');
  const x25519Secret = crypto.diffieHellman({
    privateKey: ephemeralX25519.privateKey,
    publicKey: serverPub.x25519PublicKey,
  });

  const kemResult = crypto.encapsulate(serverPub.mlKemPublicKey);
  const salt = crypto.randomBytes(32);
  const createdAtMs = Date.now();
  const expiresAtMs = createdAtMs + ttlMs;

  const { c2sKey, s2cKey } = deriveSessionKeys(x25519Secret, kemResult.sharedKey, salt, sessionId);

  const handshakeCore = {
    suite: PQC_SUITE_ID,
    sessionId,
    createdAtMs,
    expiresAtMs,
    serverFingerprint: serverPub.fingerprint,
    clientPublicBundle: exportPublicBundle(clientIdentity),
    ephemeralX25519PubPem: ephemeralX25519.publicKey.export({ type: 'spki', format: 'pem' }),
    mlKemCiphertextB64: kemResult.ciphertext.toString('base64'),
    saltB64: salt.toString('base64'),
  };

  const signature = signWithMlDsa(
    Buffer.from(JSON.stringify(handshakeCore), 'utf8'),
    clientIdentity.mlDsa.privateKey
  );

  const state = {
    sessionId,
    expiresAtMs,
    c2sKey,
    s2cKey,
    nextSendSeq: 1,
    nextRecvSeq: 1,
  };

  return {
    handshakeRequest: {
      ...handshakeCore,
      signatureB64: signature.toString('base64'),
    },
    encryptRequest(payload) {
      if (Date.now() > state.expiresAtMs) {
        throw new Error('Sesi saluran PQC klien telah kedaluwarsa.');
      }
      const seq = state.nextSendSeq;
      state.nextSendSeq += 1;
      return encryptFrame(state.c2sKey, state.sessionId, 'c2s', seq, payload, clientIdentity.mlDsa.privateKey);
    },
    decryptResponse(frame) {
      if (Date.now() > state.expiresAtMs) {
        throw new Error('Sesi saluran PQC klien telah kedaluwarsa.');
      }
      const seq = state.nextRecvSeq;
      const data = decryptFrame(
        state.s2cKey,
        frame,
        state.sessionId,
        's2c',
        seq,
        serverPub.mlDsaPublicKey
      );
      state.nextRecvSeq += 1;
      return data;
    },
  };
}

// Manajer sesi saluran terenkripsi PQC di sisi server (lokal & stateless cloud).
export class PqcChannelManager {
  constructor(serverIdentity, { maxSessions = 500, defaultTtlMs = DEFAULT_SESSION_TTL_MS, stateStore = null } = {}) {
    this.serverIdentity = serverIdentity;
    this.maxSessions = maxSessions;
    this.defaultTtlMs = defaultTtlMs;
    this.stateStore = stateStore;
    this.sessions = new Map();
  }

  pruneExpired() {
    const now = Date.now();
    for (const [id, session] of this.sessions.entries()) {
      if (now > session.expiresAtMs) {
        this.sessions.delete(id);
      }
    }
  }

  async saveSessionRecord(session) {
    this.sessions.set(session.sessionId, session);
    if (this.stateStore) {
      await this.stateStore.set(
        'pqc_sessions',
        session.sessionId,
        {
          sessionId: session.sessionId,
          clientFingerprint: session.clientFingerprint,
          clientMlDsaPublicKeyPem: session.clientMlDsaPublicKey.export({ type: 'spki', format: 'pem' }),
          c2sKeyB64: session.c2sKey.toString('base64'),
          s2cKeyB64: session.s2cKey.toString('base64'),
          expiresAtMs: session.expiresAtMs,
          nextRecvSeq: session.nextRecvSeq,
          nextSendSeq: session.nextSendSeq,
        },
        { ttlMs: Math.max(1000, session.expiresAtMs - Date.now()) }
      );
    }
  }

  async loadSessionRecord(sessionId) {
    if (this.stateStore) {
      const persisted = await this.stateStore.get('pqc_sessions', sessionId);
      if (!persisted) return null;
      return {
        sessionId: persisted.sessionId,
        clientFingerprint: persisted.clientFingerprint,
        clientMlDsaPublicKey: crypto.createPublicKey(persisted.clientMlDsaPublicKeyPem),
        c2sKey: Buffer.from(persisted.c2sKeyB64, 'base64'),
        s2cKey: Buffer.from(persisted.s2cKeyB64, 'base64'),
        expiresAtMs: persisted.expiresAtMs,
        nextRecvSeq: persisted.nextRecvSeq,
        nextSendSeq: persisted.nextSendSeq,
      };
    }
    return this.sessions.get(sessionId) || null;
  }

  async acceptHandshake(handshake) {
    this.pruneExpired();

    if (!handshake || handshake.suite !== PQC_SUITE_ID) {
      throw new Error('Suite kriptografi handshake tidak valid.');
    }
    if (handshake.serverFingerprint !== this.serverIdentity.fingerprint) {
      throw new Error('Sidik jari server pada handshake tidak cocok.');
    }

    const clientPub = importPublicBundle(handshake.clientPublicBundle);
    const { signatureB64, ...handshakeCore } = handshake;
    if (!signatureB64) {
      throw new Error('Handshake tidak memiliki tanda tangan ML-DSA-65.');
    }

    const validSig = verifyWithMlDsa(
      Buffer.from(JSON.stringify(handshakeCore), 'utf8'),
      signatureB64,
      clientPub.mlDsaPublicKey
    );
    if (!validSig) {
      throw new Error('Tanda tangan ML-DSA-65 klien pada handshake tidak valid.');
    }

    const now = Date.now();
    const expiresAtMs = Math.min(
      Number(handshake.expiresAtMs) || now + this.defaultTtlMs,
      now + this.defaultTtlMs
    );
    if (expiresAtMs <= now) {
      throw new Error('Handshake sudah kedaluwarsa.');
    }

    const ephemeralPub = crypto.createPublicKey(handshake.ephemeralX25519PubPem);
    const x25519Secret = crypto.diffieHellman({
      privateKey: this.serverIdentity.x25519.privateKey,
      publicKey: ephemeralPub,
    });
    const mlKemSecret = crypto.decapsulate(
      this.serverIdentity.mlKem.privateKey,
      Buffer.from(handshake.mlKemCiphertextB64, 'base64')
    );
    const salt = Buffer.from(handshake.saltB64, 'base64');

    const { c2sKey, s2cKey } = deriveSessionKeys(
      x25519Secret,
      mlKemSecret,
      salt,
      handshake.sessionId
    );

    if (this.sessions.size >= this.maxSessions) {
      const oldestKey = this.sessions.keys().next().value;
      if (oldestKey) this.sessions.delete(oldestKey);
    }

    const sessionRecord = {
      sessionId: handshake.sessionId,
      clientFingerprint: clientPub.fingerprint,
      clientMlDsaPublicKey: clientPub.mlDsaPublicKey,
      c2sKey,
      s2cKey,
      expiresAtMs,
      nextRecvSeq: 1,
      nextSendSeq: 1,
    };

    await this.saveSessionRecord(sessionRecord);

    const receiptCore = {
      suite: PQC_SUITE_ID,
      sessionId: handshake.sessionId,
      serverFingerprint: this.serverIdentity.fingerprint,
      clientFingerprint: clientPub.fingerprint,
      expiresAtMs,
      acceptedAtMs: now,
    };
    const receiptSig = signWithMlDsa(
      Buffer.from(JSON.stringify(receiptCore), 'utf8'),
      this.serverIdentity.mlDsa.privateKey
    );

    return {
      ...receiptCore,
      signatureB64: receiptSig.toString('base64'),
    };
  }

  async unwrapRequest(frame) {
    const session = await this.loadSessionRecord(frame?.sessionId);
    if (!session) {
      throw new Error('Sesi saluran PQC tidak ditemukan atau sudah berakhir.');
    }
    if (Date.now() > session.expiresAtMs) {
      this.sessions.delete(frame.sessionId);
      if (this.stateStore) await this.stateStore.delete('pqc_sessions', frame.sessionId);
      throw new Error('Sesi saluran PQC telah kedaluwarsa.');
    }

    const expectedSeq = session.nextRecvSeq;
    const payload = decryptFrame(
      session.c2sKey,
      frame,
      session.sessionId,
      'c2s',
      expectedSeq,
      session.clientMlDsaPublicKey
    );
    session.nextRecvSeq += 1;
    await this.saveSessionRecord(session);

    return {
      sessionId: session.sessionId,
      clientFingerprint: session.clientFingerprint,
      payload,
      encryptResponse: async (responsePayload) => {
        const seq = session.nextSendSeq;
        session.nextSendSeq += 1;
        await this.saveSessionRecord(session);
        return encryptFrame(
          session.s2cKey,
          session.sessionId,
          's2c',
          seq,
          responsePayload,
          this.serverIdentity.mlDsa.privateKey
        );
      },
    };
  }
}
