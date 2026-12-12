// Loader kebijakan multibahasa (id & en) & keselarasan budaya dengan verifikasi tanda tangan ML-DSA-65.

import crypto from 'node:crypto';
import fs from 'node:fs/promises';
import path from 'node:path';
import { signWithMlDsa, verifyWithMlDsa } from '../crypto/pqcEngine.js';

export class CulturalPolicyManager {
  constructor(policyFilePath, vaultDir, identity) {
    this.policyFilePath = policyFilePath;
    this.sigFilePath = path.join(vaultDir, 'cultural-policies.sig.json');
    this.identity = identity;
    this.policies = null;
    this.verified = false;
  }

  // Memuat dan memverifikasi integritas file kebijakan menggunakan tanda tangan ML-DSA-65.
  async loadAndVerify({ allowInitialSign = true } = {}) {
    const rawBytes = await fs.readFile(this.policyFilePath);
    const sha256 = crypto.createHash('sha256').update(rawBytes).digest('hex');

    const envSigB64 = process.env.POLICY_SIGNATURE_B64?.trim();
    const envSha256 = process.env.POLICY_SHA256?.trim();
    if (envSigB64) {
      if (envSha256 && envSha256 !== sha256) {
        throw new Error('Hash SHA-256 kebijakan budaya berubah tanpa otorisasi: fail-closed.');
      }
      const sigOk = verifyWithMlDsa(rawBytes, envSigB64, this.identity.mlDsa.publicKey);
      if (!sigOk) {
        throw new Error('Verifikasi tanda tangan ML-DSA-65 kebijakan budaya (env) gagal: indikasi manipulasi.');
      }
      this.policies = JSON.parse(rawBytes.toString('utf8'));
      this.verified = true;
      return this.policies;
    }

    let sigData = null;
    try {
      const sigRaw = await fs.readFile(this.sigFilePath, 'utf8');
      sigData = JSON.parse(sigRaw);
    } catch (err) {
      if (err?.code !== 'ENOENT' || !allowInitialSign) {
        throw new Error('Tanda tangan ML-DSA-65 kebijakan budaya tidak ditemukan: fail-closed.');
      }
    }

    if (!sigData) {
      const signature = signWithMlDsa(rawBytes, this.identity.mlDsa.privateKey);
      sigData = {
        algorithm: 'ML-DSA-65',
        signerFingerprint: this.identity.fingerprint,
        sha256,
        signatureB64: signature.toString('base64'),
        signedAt: new Date().toISOString(),
      };
      await fs.mkdir(path.dirname(this.sigFilePath), { recursive: true, mode: 0o700 });
      await fs.writeFile(this.sigFilePath, JSON.stringify(sigData, null, 2), { mode: 0o600 });
    } else {
      if (sigData.sha256 !== sha256) {
        throw new Error('Hash SHA-256 kebijakan budaya berubah tanpa otorisasi: fail-closed.');
      }
      const sigOk = verifyWithMlDsa(rawBytes, sigData.signatureB64, this.identity.mlDsa.publicKey);
      if (!sigOk) {
        throw new Error('Verifikasi tanda tangan ML-DSA-65 kebijakan budaya gagal: indikasi manipulasi.');
      }
    }

    this.policies = JSON.parse(rawBytes.toString('utf8'));
    this.verified = true;
    return this.policies;
  }

  resolveLocale(locale) {
    if (!this.policies) {
      throw new Error('Kebijakan budaya belum dimuat dan diverifikasi.');
    }
    const normalized = typeof locale === 'string' ? locale.toLowerCase().trim() : '';
    if (normalized && this.policies.locales[normalized]) {
      return normalized;
    }
    return this.policies.default_locale || 'id';
  }

  getProfile(locale) {
    const resolved = this.resolveLocale(locale);
    return {
      locale: resolved,
      standards: this.policies.standards,
      ...this.policies.locales[resolved],
    };
  }

  getMessage(locale, messageKey) {
    const profile = this.getProfile(locale);
    return profile.messages?.[messageKey] || messageKey;
  }
}
