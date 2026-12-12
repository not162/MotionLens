// Penyimpanan aman terenkripsi pasca-kuantum untuk:
// - data_storage (data operasional / template terenkripsi PQC)
// - data_access_log (audit akses data terenkripsi PQC)
// - review_log (audit keputusan etika, LLM oversight, dan safety override terenkripsi PQC)
// Semua entri dirantai hash SHA-256 + ditandatangani ML-DSA-65 dan dienkripsi Hybrid PQC
// SEBELUM disimpan ke Vercel Blob (private) / Neon Postgres / vault lokal terenkripsi.

import crypto from 'node:crypto';
import fs from 'node:fs/promises';
import path from 'node:path';
import {
  PQC_SUITE_ID,
  exportPublicBundle,
  encryptPqcEnvelope,
  decryptPqcEnvelope,
  signWithMlDsa,
  verifyWithMlDsa,
} from '../crypto/pqcEngine.js';

const GENESIS_HASH = '0'.repeat(64);
const VALID_STORES = new Set(['data_storage', 'data_access_log', 'review_log']);

// Kebijakan penyimpanan sesuai spesifikasi keamanan pasca-kuantum.
export function getStoragePolicyStatus() {
  const hasVercelBlob = Boolean(process.env.BLOB_READ_WRITE_TOKEN?.trim());
  const hasNeonDb = Boolean(process.env.DATABASE_URL?.trim());
  const requireCloud = process.env.POLICY_REQUIRE_CLOUD === 'true';

  let activeDriver = 'local_pqc_vault';
  if (hasNeonDb) activeDriver = 'neon_postgres_pqc';
  else if (hasVercelBlob) activeDriver = 'vercel_private_blob_pqc';

  return {
    data_encryption: 'post-quantum cryptography',
    data_storage: 'secure cloud with post-quantum encryption',
    data_access_log: 'encrypted (post-quantum)',
    review_log: 'encrypted (post-quantum)',
    strength_of_encryption: PQC_SUITE_ID,
    data_storage_policy: 'secure cloud with post-quantum encryption',
    requireCloud,
    cloudProvisioned: hasVercelBlob || hasNeonDb,
    cloudBackends: {
      vercelBlob: hasVercelBlob,
      neonPostgres: hasNeonDb,
    },
    activeDriver,
  };
}

export class PqcAuditStorage {
  constructor(vaultDir, identity, { requireCloud = process.env.POLICY_REQUIRE_CLOUD === 'true' } = {}) {
    this.vaultDir = vaultDir;
    this.identity = identity;
    this.publicBundle = exportPublicBundle(identity);
    this.requireCloud = requireCloud;
    this.neonSql = null;
    this.blobPut = null;
    this.blobList = null;
    this.blobGet = null;
    this.writeQueues = new Map();
  }

  async init() {
    const hasNeon = Boolean(process.env.DATABASE_URL?.trim());
    const hasBlob = Boolean(process.env.BLOB_READ_WRITE_TOKEN?.trim());

    if (hasNeon) {
      try {
        const neonMod = await import('@neondatabase/serverless');
        this.neonSql = neonMod.neon(process.env.DATABASE_URL);
        await this.neonSql`
          CREATE TABLE IF NOT EXISTS pqc_records (
            id TEXT PRIMARY KEY,
            store_name TEXT NOT NULL,
            seq INTEGER NOT NULL,
            prev_hash TEXT NOT NULL,
            entry_hash TEXT NOT NULL,
            envelope_json TEXT NOT NULL,
            chain_sig_b64 TEXT NOT NULL,
            created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
          )
        `;
      } catch (err) {
        if (this.requireCloud) {
          throw new Error(`Driver Neon Postgres gagal diinisialisasi (fail-closed): ${err.message}`);
        }
      }
    }

    if (hasBlob && !this.neonSql) {
      try {
        const blobMod = await import('@vercel/blob');
        this.blobPut = blobMod.put;
        this.blobList = blobMod.list;
        this.blobGet = blobMod.get;
      } catch (err) {
        if (this.requireCloud) {
          throw new Error(`Driver Vercel Blob gagal diinisialisasi (fail-closed): ${err.message}`);
        }
      }
    }

    if (this.requireCloud && !this.neonSql && !this.blobPut) {
      throw new Error(
        'POLICY_REQUIRE_CLOUD=true namun BLOB_READ_WRITE_TOKEN atau DATABASE_URL (beserta paket resminya) belum tersedia: penyimpanan ditolak (fail-closed).'
      );
    }

    // Buat direktori vault lokal hanya saat menggunakan penyimpanan disk lokal.
    if (!this.neonSql && !this.blobPut) {
      for (const storeName of VALID_STORES) {
        await fs.mkdir(path.join(this.vaultDir, storeName), { recursive: true, mode: 0o700 });
      }
    }
  }

  // Menjalankan penulisan secara serial per store agar rantai hash tetap konsisten.
  enqueueStoreWrite(storeName, task) {
    const prev = this.writeQueues.get(storeName) || Promise.resolve();
    const next = prev.then(task, task);
    this.writeQueues.set(storeName, next.catch(() => {}));
    return next;
  }

  async readRawEntries(storeName) {
    if (!VALID_STORES.has(storeName)) {
      throw new Error(`Nama store tidak dikenal: ${storeName}`);
    }

    if (this.neonSql) {
      const rows = await this.neonSql`
        SELECT id, store_name, seq, prev_hash, entry_hash, envelope_json, chain_sig_b64, created_at
        FROM pqc_records
        WHERE store_name = ${storeName}
        ORDER BY seq ASC
      `;
      return rows.map((row) => ({
        id: row.id,
        storeName: row.store_name,
        seq: Number(row.seq),
        prevHash: row.prev_hash,
        entryHash: row.entry_hash,
        envelope: JSON.parse(row.envelope_json),
        chainSigB64: row.chain_sig_b64,
        createdAt: new Date(row.created_at).toISOString(),
      }));
    }

    if (this.blobList && this.blobGet) {
      const blobs = [];
      let cursor;
      do {
        const page = await this.blobList({ prefix: `hazard-bot/${storeName}/`, cursor });
        blobs.push(...page.blobs);
        cursor = page.hasMore ? page.cursor : undefined;
      } while (cursor);

      const sorted = [...blobs].sort((a, b) => a.pathname.localeCompare(b.pathname));
      const entries = [];
      for (const item of sorted) {
        const res = await this.blobGet(item.pathname, { access: 'private', useCache: false });
        if (res?.statusCode === 200 && res.stream) {
          const text = await new Response(res.stream).text();
          entries.push(JSON.parse(text));
        }
      }
      entries.sort((a, b) => a.seq - b.seq);
      return entries;
    }

    const logFile = path.join(this.vaultDir, storeName, 'chain.ndjson');
    try {
      const content = await fs.readFile(logFile, 'utf8');
      return content
        .split('\n')
        .filter((line) => line.trim().length > 0)
        .map((line) => JSON.parse(line));
    } catch (err) {
      if (err?.code === 'ENOENT') return [];
      throw err;
    }
  }

  // Menulis record baru terenkripsi Hybrid PQC dengan rantai hash SHA-256 + tanda tangan ML-DSA-65.
  async appendEncryptedRecord(storeName, payload, { recordType = 'event', actor = 'system', skipAccessLog = false } = {}) {
    if (!VALID_STORES.has(storeName)) {
      throw new Error(`Nama store tidak valid: ${storeName}`);
    }

    const written = await this.enqueueStoreWrite(storeName, async () => {
      const existing = await this.readRawEntries(storeName);
      const last = existing[existing.length - 1];
      const seq = last ? last.seq + 1 : 1;
      const prevHash = last ? last.entryHash : GENESIS_HASH;
      const createdAt = new Date().toISOString();
      const id = crypto.randomUUID();

      const sensitiveBody = {
        id,
        recordType,
        actor,
        createdAt,
        payload,
      };

      // Enkripsi payload penuh dengan Hybrid PQC SEBELUM disimpan.
      const envelope = encryptPqcEnvelope(
        sensitiveBody,
        this.publicBundle,
        this.identity,
        `store:${storeName}:seq:${seq}`
      );

      // Rantai hash mencakup seq, prevHash, dan ciphertext amplop sehingga manipulasi terdeteksi.
      const chainCore = JSON.stringify({
        id,
        storeName,
        seq,
        prevHash,
        createdAt,
        ciphertextB64: envelope.ciphertextB64,
        envelopeSigB64: envelope.signatureB64,
      });
      const entryHash = crypto.createHash('sha256').update(chainCore).digest('hex');
      const chainSigB64 = signWithMlDsa(
        Buffer.from(`${storeName}:${seq}:${entryHash}`, 'utf8'),
        this.identity.mlDsa.privateKey
      ).toString('base64');

      const storedEntry = {
        id,
        storeName,
        seq,
        prevHash,
        entryHash,
        createdAt,
        envelope,
        chainSigB64,
      };

      if (this.neonSql) {
        await this.neonSql`
          INSERT INTO pqc_records (id, store_name, seq, prev_hash, entry_hash, envelope_json, chain_sig_b64, created_at)
          VALUES (${id}, ${storeName}, ${seq}, ${prevHash}, ${entryHash}, ${JSON.stringify(envelope)}, ${chainSigB64}, ${createdAt})
        `;
      } else if (this.blobPut) {
        const paddedSeq = String(seq).padStart(8, '0');
        await this.blobPut(
          `hazard-bot/${storeName}/${paddedSeq}-${id}.json`,
          JSON.stringify(storedEntry),
          { access: 'private', addRandomSuffix: false, contentType: 'application/json' }
        );
      } else {
        if (this.requireCloud) {
          throw new Error('Penyimpanan cloud diwajibkan oleh kebijakan tetapi tidak aktif.');
        }
        const logFile = path.join(this.vaultDir, storeName, 'chain.ndjson');
        await fs.appendFile(logFile, `${JSON.stringify(storedEntry)}\n`, { mode: 0o600 });
      }

      return {
        id,
        storeName,
        seq,
        entryHash,
        createdAt,
        suite: PQC_SUITE_ID,
      };
    });

    // Setiap penulisan ke data_storage otomatis dicatat pada data_access_log terenkripsi PQC.
    if (!skipAccessLog && storeName === 'data_storage') {
      await this.appendEncryptedRecord(
        'data_access_log',
        {
          action: 'WRITE_ENCRYPTED_DATA',
          targetStore: storeName,
          targetRecordId: written.id,
          targetSeq: written.seq,
          actor,
        },
        { recordType: 'access_audit', actor, skipAccessLog: true }
      );
    }

    return written;
  }

  // Memverifikasi integritas rantai hash dan tanda tangan ML-DSA-65 serta mendekripsi isi log/data.
  async readAndVerifyStore(storeName, { actor = 'auditor', logAccess = true } = {}) {
    const entries = await this.readRawEntries(storeName);
    let expectedPrevHash = GENESIS_HASH;
    const verifiedRecords = [];

    for (const entry of entries) {
      if (entry.prevHash !== expectedPrevHash) {
        throw new Error(
          `Pelanggaran integritas rantai hash pada ${storeName} seq ${entry.seq}: prevHash tidak cocok.`
        );
      }

      const chainCore = JSON.stringify({
        id: entry.id,
        storeName: entry.storeName,
        seq: entry.seq,
        prevHash: entry.prevHash,
        createdAt: entry.createdAt,
        ciphertextB64: entry.envelope?.ciphertextB64,
        envelopeSigB64: entry.envelope?.signatureB64,
      });
      const recomputedHash = crypto.createHash('sha256').update(chainCore).digest('hex');
      if (recomputedHash !== entry.entryHash) {
        throw new Error(`Pelanggaran integritas hash isi pada ${storeName} seq ${entry.seq}.`);
      }

      const chainSigValid = verifyWithMlDsa(
        Buffer.from(`${entry.storeName}:${entry.seq}:${entry.entryHash}`, 'utf8'),
        entry.chainSigB64,
        this.identity.mlDsa.publicKey
      );
      if (!chainSigValid) {
        throw new Error(`Tanda tangan ML-DSA-65 rantai audit tidak valid pada ${storeName} seq ${entry.seq}.`);
      }

      const decryptedBuf = decryptPqcEnvelope(entry.envelope, this.identity, this.publicBundle);
      const decryptedObj = JSON.parse(decryptedBuf.toString('utf8'));
      verifiedRecords.push({
        seq: entry.seq,
        entryHash: entry.entryHash,
        ...decryptedObj,
      });

      expectedPrevHash = entry.entryHash;
    }

    if (logAccess && storeName !== 'data_access_log') {
      await this.appendEncryptedRecord(
        'data_access_log',
        {
          action: 'READ_VERIFIED_STORE',
          targetStore: storeName,
          recordCount: verifiedRecords.length,
          actor,
        },
        { recordType: 'access_audit', actor, skipAccessLog: true }
      );
    }

    return {
      storeName,
      integrityVerified: true,
      count: verifiedRecords.length,
      records: verifiedRecords,
    };
  }
}
