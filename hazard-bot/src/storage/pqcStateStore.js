// Penyimpanan state sementara/permanen (sesi saluran PQC, tantangan liveness, template biometrik,
// kredensial supervisor, dan telemetri terakhir) yang dienkripsi Hybrid PQC di Vercel Private Blob
// agar seluruh state tetap konsisten antar instance serverless Fluid Compute.

import {
  exportPublicBundle,
  encryptPqcEnvelope,
  decryptPqcEnvelope,
} from '../crypto/pqcEngine.js';

export class PqcStateStore {
  constructor(identity, { useBlob = Boolean(process.env.BLOB_READ_WRITE_TOKEN?.trim()) } = {}) {
    this.identity = identity;
    this.publicBundle = exportPublicBundle(identity);
    this.useBlob = useBlob;
    this.memory = new Map();
    this.blobApi = null;
  }

  async init() {
    if (!this.useBlob) return;
    this.blobApi = await import('@vercel/blob');
  }

  makeKey(namespace, key) {
    const safeNs = String(namespace).replace(/[^a-zA-Z0-9_-]/g, '_');
    const safeKey = String(key).replace(/[^a-zA-Z0-9_.-]/g, '_');
    return `hazard-bot/state/${safeNs}/${safeKey}.json`;
  }

  async set(namespace, key, value, { ttlMs = null } = {}) {
    const pathname = this.makeKey(namespace, key);
    const expiresAtMs = ttlMs ? Date.now() + ttlMs : null;
    const envelope = encryptPqcEnvelope(
      { value, expiresAtMs },
      this.publicBundle,
      this.identity,
      `state:${namespace}:${key}`
    );

    if (this.blobApi) {
      await this.blobApi.put(pathname, JSON.stringify(envelope), {
        access: 'private',
        allowOverwrite: true,
        addRandomSuffix: false,
        contentType: 'application/json',
      });
      return;
    }

    this.memory.set(pathname, envelope);
  }

  async get(namespace, key) {
    const pathname = this.makeKey(namespace, key);
    let envelope = null;

    if (this.blobApi) {
      const res = await this.blobApi.get(pathname, { access: 'private', useCache: false });
      if (!res || res.statusCode !== 200 || !res.stream) {
        return null;
      }
      const raw = await new Response(res.stream).text();
      envelope = JSON.parse(raw);
    } else {
      envelope = this.memory.get(pathname) || null;
    }

    if (!envelope) return null;

    const decrypted = JSON.parse(
      decryptPqcEnvelope(envelope, this.identity, this.publicBundle).toString('utf8')
    );

    if (decrypted.expiresAtMs && Date.now() > decrypted.expiresAtMs) {
      await this.delete(namespace, key);
      return null;
    }

    return decrypted.value;
  }

  async delete(namespace, key) {
    const pathname = this.makeKey(namespace, key);
    if (this.blobApi) {
      await this.blobApi.del(pathname).catch(() => {});
      return;
    }
    this.memory.delete(pathname);
  }
}
