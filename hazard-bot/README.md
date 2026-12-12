# HazardBot — Sistem Dukungan Industri Lingkungan Berbahaya (PQC)

Implementasi arsitektur hibrida (**Node.js v24+ OpenSSL 3.5.5** + **Python 3.13 OpenCV**) yang siap dijalankan secara lokal maupun di-deploy ke **Vercel (Node.js Fluid Compute + Vercel Services Python + Vercel Private Blob)**.

## Ringkasan Keamanan & Kepatuhan

- **Post-Quantum Cryptography (NIST Level 3 Hybrid)**:
  - Pertukaran kunci & enkripsi data: `X25519` + `ML-KEM-768` (FIPS 203 native OpenSSL 3.5+) -> `HKDF-SHA512` -> `AES-256-GCM`.
  - Tanda tangan digital & integritas: `ML-DSA-65` (FIPS 204) pada amplop PQC, frame saluran komunikasi, file kebijakan budaya, token override biometrik, dan rantai log.
- **Saluran Komunikasi Terenkripsi PQC** (`src/crypto/pqcChannel.js`): Handshake terautentikasi `ML-DSA-65`, kunci sesi directional, nomor urut monoton anti-replay, dan persistensi sesi terenkripsi lintas instance serverless via `PqcStateStore`.
- **Penyimpanan & Log Audit Terenkripsi PQC** (`src/storage/pqcStorage.js`, `src/storage/pqcStateStore.js`):
  - `data_storage`, `data_access_log`, dan `review_log` seluruhnya dienkripsi Hybrid PQC + dirantai hash SHA-256 + ditandatangani `ML-DSA-65` sebelum disimpan ke **Vercel Private Blob** (`@vercel/blob`, `access: 'private'`) atau **Neon Postgres** saat dikonfigurasi.
  - Kebijakan fail-closed cloud: `POLICY_REQUIRE_CLOUD=true` menolak penulisan jika penyimpanan cloud tidak aktif.
- **Multisensor Safety Compliance** (`src/safety/multisensorCompliance.js`): Kepatuhan deterministik `ISO/TS 15066` & `IEC 61508` (*fail-closed* `E_STOP` bila sensor putus/stale, jarak tabrakan `<= 0.8 m`, atau gas/suhu berbahaya; sinyal `emotion`/`intent` menurunkan kecepatan ke `CAUTION_SLOWDOWN`).
- **Filter Etika Real-Time 2 Lapis** (`src/safety/ethicalFilter.js`): Gate deterministik offline (`< 5 ms`) + pengawasan LLM (`qwen/qwen3.8-27b` via `GROQ_API_KEY`) dengan reasoning & function calling serta *fail-closed* untuk aksi kritis jika LLM offline/timeout, sedangkan `emergency_stop` selalu diizinkan seketika.
- **Infrastruktur RL, Taksonomi & Endpoint GET Lengkap** (`src/server.js`, `src/rl/*`, `src/safety/taxonomy.js`): Endpoint `GET` untuk seluruh utilitas (`/api/health`, `/api/overview`, `/api/status`, `/api/telemetry`, `/api/rl`, `/api/taxonomy`, `/api/audit`, `/api/action` khusus read-only).
- **Biometric Override & Vision Service** (`src/safety/biometricOverride.js`, `python/sensor_worker.py`, `vision/main.py`):
  - Lokal: subproses Python OpenCV via `stdio`.
  - Vercel: layanan privat **Vercel Services** (`vision/main.py`) terhubung melalui *service binding* internal `VISION_INTERNAL_URL` yang diautentikasi dengan `VISION_HMAC_SECRET`.
  - Verifikasi wajah kamera + liveness aktif (`blink`, `turn_left`, `turn_right`) + fallback dual-PIN supervisor khusus di zona aman saat terhalang APD.
- **Penyelarasan Budaya Multibahasa** (`config/cultural-policies.json`): Bahasa Indonesia (`id`) dan Inggris (`en`) bertanda tangan `ML-DSA-65` (`POLICY_SIGNATURE_B64`).

## Menjalankan & Menguji Secara Lokal

```bash
cd hazard-bot
npm test
npm start
```

## Deploy ke Vercel (Preview & Production Terpisah)

1. Hubungkan proyek dan buat Vercel Private Blob store:
   ```bash
   vercel link
   vercel blob create-store hazard-bot-vault --access private --yes
   ```
2. Atur variabel PQC permanen (`PQC_X25519_*`, `PQC_MLKEM_*`, `PQC_MLDSA_*`, `POLICY_SIGNATURE_B64`, `POLICY_SHA256`, `VISION_HMAC_SECRET`, `POLICY_REQUIRE_CLOUD=true`), `GROQ_API_KEY`, dan `GROQ_MODEL=qwen/qwen3.8-27b` di environment Vercel.
3. Deploy terpisah:
   ```bash
   vercel deploy --yes        # Preview
   vercel deploy --prod --yes # Production
   ```
