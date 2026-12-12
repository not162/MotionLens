// Mesin Kriptografi Post-Quantum (Hybrid NIST Level 3) menggunakan OpenSSL 3.5.5 native di Node.js v24+.
// Primitif yang digunakan:
// - Key Encapsulation: Hybrid X25519 + ML-KEM-768 (FIPS 203)
// - Key Derivation: HKDF-SHA512
// - Authenticated Encryption: AES-256-GCM
// - Digital Signature: ML-DSA-65 (FIPS 204)

import crypto from 'node:crypto';
import fs from 'node:fs/promises';
import path from 'node:path';

export const PQC_SUITE_ID = 'HYBRID-X25519-MLKEM768-AES256GCM-MLDSA65';
const HKDF_INFO_PREFIX = Buffer.from('hazard-bot:pqc-envelope:v1', 'utf8');

// Memastikan runtime Node/OpenSSL mendukung algoritma PQC yang disyaratkan.
export function assertPqcSupport() {
  if (typeof crypto.encapsulate !== 'function' || typeof crypto.decapsulate !== 'function') {
    throw new Error('Runtime Node.js tidak mendukung crypto.encapsulate/decapsulate (butuh Node v24+ / OpenSSL 3.5+).');
  }
  const probeKem = crypto.generateKeyPairSync('ml-kem-768');
  const probeDsa = crypto.generateKeyPairSync('ml-dsa-65');
  if (!probeKem?.publicKey || !probeDsa?.publicKey) {
    throw new Error('Algoritma ML-KEM-768 atau ML-DSA-65 tidak tersedia pada OpenSSL aktif.');
  }
}

// Menghasilkan bundel pasangan kunci identitas layanan: X25519, ML-KEM-768, dan ML-DSA-65.
export function generateIdentityBundle() {
  const x25519 = crypto.generateKeyPairSync('x25519');
  const mlKem = crypto.generateKeyPairSync('ml-kem-768');
  const mlDsa = crypto.generateKeyPairSync('ml-dsa-65');

  return {
    suite: PQC_SUITE_ID,
    x25519,
    mlKem,
    mlDsa,
    fingerprint: computePublicFingerprint(x25519.publicKey, mlKem.publicKey, mlDsa.publicKey),
  };
}

// Menghitung sidik jari SHA-256 deterministik atas kunci publik identitas.
export function computePublicFingerprint(x25519Pub, mlKemPub, mlDsaPub) {
  const hash = crypto.createHash('sha256');
  hash.update(x25519Pub.export({ type: 'spki', format: 'der' }));
  hash.update(mlKemPub.export({ type: 'spki', format: 'der' }));
  hash.update(mlDsaPub.export({ type: 'spki', format: 'der' }));
  return hash.digest('hex');
}

// Mengekspor hanya kunci publik agar dapat dibagikan ke rekan komunikasi / klien.
export function exportPublicBundle(identity) {
  return {
    suite: PQC_SUITE_ID,
    fingerprint: identity.fingerprint,
    x25519PublicKeyPem: identity.x25519.publicKey.export({ type: 'spki', format: 'pem' }),
    mlKemPublicKeyPem: identity.mlKem.publicKey.export({ type: 'spki', format: 'pem' }),
    mlDsaPublicKeyPem: identity.mlDsa.publicKey.export({ type: 'spki', format: 'pem' }),
  };
}

// Mengimpor bundel kunci publik dari PEM.
export function importPublicBundle(bundle) {
  if (!bundle?.x25519PublicKeyPem || !bundle?.mlKemPublicKeyPem || !bundle?.mlDsaPublicKeyPem) {
    throw new Error('Bundel kunci publik PQC tidak lengkap.');
  }
  const x25519PublicKey = crypto.createPublicKey(bundle.x25519PublicKeyPem);
  const mlKemPublicKey = crypto.createPublicKey(bundle.mlKemPublicKeyPem);
  const mlDsaPublicKey = crypto.createPublicKey(bundle.mlDsaPublicKeyPem);

  return {
    suite: bundle.suite || PQC_SUITE_ID,
    fingerprint: computePublicFingerprint(x25519PublicKey, mlKemPublicKey, mlDsaPublicKey),
    x25519PublicKey,
    mlKemPublicKey,
    mlDsaPublicKey,
  };
}

// Memuat atau membuat kunci identitas layanan secara aman (dari env atau vault lokal terisolasi).
export async function loadOrCreateIdentity(vaultDir, { allowGenerate = true } = {}) {
  assertPqcSupport();

  const envKeys = {
    xPriv: process.env.PQC_X25519_PRIVATE_PEM,
    xPub: process.env.PQC_X25519_PUBLIC_PEM,
    kemPriv: process.env.PQC_MLKEM_PRIVATE_PEM,
    kemPub: process.env.PQC_MLKEM_PUBLIC_PEM,
    dsaPriv: process.env.PQC_MLDSA_PRIVATE_PEM,
    dsaPub: process.env.PQC_MLDSA_PUBLIC_PEM,
  };

  if (Object.values(envKeys).every((v) => typeof v === 'string' && v.trim().length > 0)) {
    const x25519 = {
      privateKey: crypto.createPrivateKey(envKeys.xPriv),
      publicKey: crypto.createPublicKey(envKeys.xPub),
    };
    const mlKem = {
      privateKey: crypto.createPrivateKey(envKeys.kemPriv),
      publicKey: crypto.createPublicKey(envKeys.kemPub),
    };
    const mlDsa = {
      privateKey: crypto.createPrivateKey(envKeys.dsaPriv),
      publicKey: crypto.createPublicKey(envKeys.dsaPub),
    };
    return {
      suite: PQC_SUITE_ID,
      x25519,
      mlKem,
      mlDsa,
      fingerprint: computePublicFingerprint(x25519.publicKey, mlKem.publicKey, mlDsa.publicKey),
    };
  }

  const keyDir = path.join(vaultDir, 'keys');
  const keyFile = path.join(keyDir, 'identity-pqc.json');

  try {
    const raw = await fs.readFile(keyFile, 'utf8');
    const parsed = JSON.parse(raw);
    const x25519 = {
      privateKey: crypto.createPrivateKey(parsed.x25519PrivatePem),
      publicKey: crypto.createPublicKey(parsed.x25519PublicPem),
    };
    const mlKem = {
      privateKey: crypto.createPrivateKey(parsed.mlKemPrivatePem),
      publicKey: crypto.createPublicKey(parsed.mlKemPublicPem),
    };
    const mlDsa = {
      privateKey: crypto.createPrivateKey(parsed.mlDsaPrivatePem),
      publicKey: crypto.createPublicKey(parsed.mlDsaPublicPem),
    };
    return {
      suite: PQC_SUITE_ID,
      x25519,
      mlKem,
      mlDsa,
      fingerprint: computePublicFingerprint(x25519.publicKey, mlKem.publicKey, mlDsa.publicKey),
    };
  } catch (err) {
    if (!allowGenerate || err?.code !== 'ENOENT') {
      throw new Error(`Gagal memuat kunci PQC (${err?.code || 'ERR'}): fail-closed.`);
    }
  }

  const identity = generateIdentityBundle();
  await fs.mkdir(keyDir, { recursive: true, mode: 0o700 });
  const serialized = {
    suite: PQC_SUITE_ID,
    fingerprint: identity.fingerprint,
    x25519PrivatePem: identity.x25519.privateKey.export({ type: 'pkcs8', format: 'pem' }),
    x25519PublicPem: identity.x25519.publicKey.export({ type: 'spki', format: 'pem' }),
    mlKemPrivatePem: identity.mlKem.privateKey.export({ type: 'pkcs8', format: 'pem' }),
    mlKemPublicPem: identity.mlKem.publicKey.export({ type: 'spki', format: 'pem' }),
    mlDsaPrivatePem: identity.mlDsa.privateKey.export({ type: 'pkcs8', format: 'pem' }),
    mlDsaPublicPem: identity.mlDsa.publicKey.export({ type: 'spki', format: 'pem' }),
  };
  await fs.writeFile(keyFile, JSON.stringify(serialized, null, 2), { mode: 0o600 });
  return identity;
}

// Menurunkan kunci simetris AES-256 dari gabungan shared secret klasik (X25519) dan PQC (ML-KEM-768).
function deriveHybridAesKey(x25519Secret, mlKemSecret, salt, contextBuffer) {
  const combinedIkm = Buffer.concat([x25519Secret, mlKemSecret]);
  const info = Buffer.concat([HKDF_INFO_PREFIX, contextBuffer]);
  const derived = crypto.hkdfSync('sha512', combinedIkm, salt, info, 32);
  return Buffer.from(derived);
}

// Menandatangani payload biner atau string dengan ML-DSA-65.
export function signWithMlDsa(data, mlDsaPrivateKey) {
  const payload = Buffer.isBuffer(data) ? data : Buffer.from(data, 'utf8');
  return crypto.sign(null, payload, mlDsaPrivateKey);
}

// Memverifikasi tanda tangan ML-DSA-65.
export function verifyWithMlDsa(data, signatureBuffer, mlDsaPublicKey) {
  const payload = Buffer.isBuffer(data) ? data : Buffer.from(data, 'utf8');
  const sig = Buffer.isBuffer(signatureBuffer)
    ? signatureBuffer
    : Buffer.from(signatureBuffer, 'base64');
  return crypto.verify(null, payload, mlDsaPublicKey, sig);
}

// Mengenkripsi objek atau buffer menjadi amplop Hybrid PQC bertanda tangan ML-DSA-65.
export function encryptPqcEnvelope(plaintext, recipientPublicBundle, signerIdentity, aadContext = 'default') {
  const recipient = recipientPublicBundle.x25519PublicKey
    ? recipientPublicBundle
    : importPublicBundle(recipientPublicBundle);

  const plaintextBuffer = Buffer.isBuffer(plaintext)
    ? plaintext
    : Buffer.from(typeof plaintext === 'string' ? plaintext : JSON.stringify(plaintext), 'utf8');

  // 1. Pertukaran kunci klasik ephemeral X25519
  const ephemeralX25519 = crypto.generateKeyPairSync('x25519');
  const x25519Secret = crypto.diffieHellman({
    privateKey: ephemeralX25519.privateKey,
    publicKey: recipient.x25519PublicKey,
  });

  // 2. Enkapsulasi kunci pasca-kuantum ML-KEM-768
  const kemResult = crypto.encapsulate(recipient.mlKemPublicKey);

  // 3. Derivasi kunci simetris gabungan via HKDF-SHA512
  const salt = crypto.randomBytes(32);
  const iv = crypto.randomBytes(12);
  const aadBuffer = Buffer.from(
    JSON.stringify({
      suite: PQC_SUITE_ID,
      context: aadContext,
      recipient: recipient.fingerprint,
      signer: signerIdentity.fingerprint,
    }),
    'utf8'
  );

  const aesKey = deriveHybridAesKey(x25519Secret, kemResult.sharedKey, salt, aadBuffer);

  // 4. Enkripsi terotentikasi AES-256-GCM
  const cipher = crypto.createCipheriv('aes-256-gcm', aesKey, iv);
  cipher.setAAD(aadBuffer);
  const ciphertext = Buffer.concat([cipher.update(plaintextBuffer), cipher.final()]);
  const authTag = cipher.getAuthTag();

  const envelopeCore = {
    suite: PQC_SUITE_ID,
    context: aadContext,
    recipientFingerprint: recipient.fingerprint,
    signerFingerprint: signerIdentity.fingerprint,
    ephemeralX25519PubPem: ephemeralX25519.publicKey.export({ type: 'spki', format: 'pem' }),
    mlKemCiphertextB64: kemResult.ciphertext.toString('base64'),
    saltB64: salt.toString('base64'),
    ivB64: iv.toString('base64'),
    authTagB64: authTag.toString('base64'),
    ciphertextB64: ciphertext.toString('base64'),
  };

  // 5. Tanda tangan ML-DSA-65 atas seluruh inti amplop
  const canonicalCore = Buffer.from(JSON.stringify(envelopeCore), 'utf8');
  const signature = signWithMlDsa(canonicalCore, signerIdentity.mlDsa.privateKey);

  return {
    ...envelopeCore,
    signatureB64: signature.toString('base64'),
  };
}

// Memverifikasi tanda tangan ML-DSA-65 lalu mendekripsi amplop Hybrid PQC.
export function decryptPqcEnvelope(envelope, recipientIdentity, expectedSignerPublicBundle) {
  if (!envelope || envelope.suite !== PQC_SUITE_ID) {
    throw new Error('Suite kriptografi amplop tidak valid atau bukan Hybrid PQC Level 3.');
  }

  const signer = expectedSignerPublicBundle.mlDsaPublicKey
    ? expectedSignerPublicBundle
    : importPublicBundle(expectedSignerPublicBundle);

  if (envelope.recipientFingerprint !== recipientIdentity.fingerprint) {
    throw new Error('Sidik jari penerima amplop tidak cocok dengan kunci identitas.');
  }
  if (envelope.signerFingerprint !== signer.fingerprint) {
    throw new Error('Sidik jari penanda tangan amplop tidak cocok.');
  }

  const { signatureB64, ...envelopeCore } = envelope;
  if (!signatureB64) {
    throw new Error('Amplop PQC tidak memiliki tanda tangan ML-DSA-65.');
  }

  const canonicalCore = Buffer.from(JSON.stringify(envelopeCore), 'utf8');
  const isSignatureValid = verifyWithMlDsa(canonicalCore, signatureB64, signer.mlDsaPublicKey);
  if (!isSignatureValid) {
    throw new Error('Verifikasi tanda tangan ML-DSA-65 gagal: amplop terindikasi dimanipulasi.');
  }

  const ephemeralPub = crypto.createPublicKey(envelope.ephemeralX25519PubPem);
  const x25519Secret = crypto.diffieHellman({
    privateKey: recipientIdentity.x25519.privateKey,
    publicKey: ephemeralPub,
  });

  const kemCiphertext = Buffer.from(envelope.mlKemCiphertextB64, 'base64');
  const mlKemSecret = crypto.decapsulate(recipientIdentity.mlKem.privateKey, kemCiphertext);

  const salt = Buffer.from(envelope.saltB64, 'base64');
  const iv = Buffer.from(envelope.ivB64, 'base64');
  const authTag = Buffer.from(envelope.authTagB64, 'base64');
  const ciphertext = Buffer.from(envelope.ciphertextB64, 'base64');

  const aadBuffer = Buffer.from(
    JSON.stringify({
      suite: PQC_SUITE_ID,
      context: envelope.context,
      recipient: recipientIdentity.fingerprint,
      signer: signer.fingerprint,
    }),
    'utf8'
  );

  const aesKey = deriveHybridAesKey(x25519Secret, mlKemSecret, salt, aadBuffer);
  const decipher = crypto.createDecipheriv('aes-256-gcm', aesKey, iv);
  decipher.setAAD(aadBuffer);
  decipher.setAuthTag(authTag);

  return Buffer.concat([decipher.update(ciphertext), decipher.final()]);
}
