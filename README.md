# MotionLens & HazardBot

Aplikasi web visi komputer client-side **MotionLens** (deteksi objek real-time, pelacakan tangan, intensitas gerak video, uji layar, scoring berbobot, pelatihan bobot, taksonomi benda hidup vs benda mati, infrastruktur RL PPO/SAC/TD-MPC, serta analisis AI Groq `qwen/qwen3.8-27b`) beserta modul industri **HazardBot** (Keamanan Post-Quantum Cryptography, Private Blob audit, Multisensor ISO/TS 15066 + IEC 61508, Biometric Liveness Override, dan Python FastAPI OpenCV).

## Fitur Utama MotionLens

- **Deteksi Objek & Segmentasi Semantik Deterministik**: Menggunakan `@tensorflow/tfjs@4.22.0`, `@tensorflow-models/coco-ssd@2.2.3`, dan `@tensorflow-models/mobilenet@2.1.1` (ROI di sekitar tangan & tengah frame) untuk membedakan **Manusia (`person`)**, **Buah (`fruit`)**, **Makhluk Hidup Lain**, dan **Benda Mati (`non-living`)** beserta mask *semantic segmentation* deterministik (`80×60` + legenda piksel: Manusia `#22c55e`, Tangan `#eab308`, Buah `#f97316`, Hidup Lain `#06b6d4`, Benda Mati `#a855f7`, Gerak Aktif `#ef4444`).
- **Kamera Depan/Belakang, Mirror & Responsif Otomatis Smartphone**: Tombol balik kamera (`user` vs `environment`), mirror horizontal terkoordinasi untuk video/foto/overlay, serta layout responsif otomatis yang menyesuaikan ukuran layar smartphone (`375px–440px`), foldable (`690px–852px`), tablet, hingga desktop tanpa pemilih dimensi manual.
- **Pelacakan Tangan**: Menggunakan `@mediapipe/hands@0.4.1675469240` (`maxNumHands=2`, `modelComplexity=0`) beserta perhitungan kecepatan gerak pergelangan tangan.
- **Deteksi Gerakan & Uji Layar**: Frame differencing `64x48` (`0–100%`) dan overlay layar penuh berurutan (Merah, Hijau, Biru, Putih, Hitam).
- **Analisis AI Qwen3.8 + Function Calling (`api/analyze.js`)**: Mendukung `GET` dan `POST` dengan model default `qwen/qwen3.8-27b`, reasoning multi-ronde terstruktur (`reasoning_format: 'parsed'`), dan 4 tool (`classify_object_taxonomy`, `get_rl_policy_summary`, `evaluate_rust_training_readiness`, `get_probabilistic_seg_and_calibration`).
- **Sistem Belakang Layar (Tanpa Tampil di Views User)**:
  - **Segmentasi Probabilistik & Capture Real-Time Kamera (`lib/ml/probabilisticSeg.js`, `index.html`, `hazard-bot/vision/main.py`)**: Menghitung distribusi posterior Softmax 7 kelas semantik, entropi Shannon ternormalisasi, serta margin kepercayaan Top-2. Setiap izin akses kamera diberikan & stream aktif berjalan, dataset fitur numerik ringan (tanpa mengunggah piksel mentah) otomatis dikirim untuk kalibrasi **Pre-Training → Labelling → Training → Post-Training (DPO-lite & Temperature Scaling) → Validasi**.
  - **Looped Transformer Mini & Cek Kompatibilitas Perangkat (`lib/ml/loopedTransformer.js`)**: Memeriksa dukungan CPU/RAM (`probeDeviceSupport`, terverifikasi pada CPU Intel Core i5-6300U + RAM 7.7 GB) agar jumlah loop (`supportedMaxLoops` 3–4), *sparse Turán attention* (`sparsityKeepRatio`), *early-exit halting*, dan interval capture kamera adaptif tetap ringan. Menggunakan 10 formula batas matematika (Cohn–Elkies sphere packing, spherical codes, non-sofic commutator defect, Connes spectral invariance, permanent circuit bound $n^4/\log n$, quantum parallel repetition, CVP lattice hardness, Ehrhart convex polytope centroid, multicolor Ramsey diversity Erdős #183, dan Turán extremal sparsity Erdős #146/#180).
  - **Pembobotan Skor & Infrastruktur RL (`lib/rl/*`, `api/rl.js`, `rust/src/main.rs`)**: Berjalan sepenuhnya di belakang layar (kartu RL dan kontrol bobot manual dihapus dari views user), dipercepat cache deterministik, mencakup **PPO**, **SAC**, **TD-MPC**, **World-Model MBPO**, **BC/IQL/GAIL**, **Bootstrapped-SAC**, **Production RLOps**, serta ekspor `mode: "rl_eval"` ke Rust.

## Struktur Proyek

```text
motionlens/
  index.html          -> UI bersih (Kamera/Video/Foto/Uji Layar/Segmentasi/Laporan), kalibrasi berjalan di belakang layar
  package.json        -> {"name":"motionlens","private":true,"type":"module"}
  api/
    analyze.js        -> Serverless Function GET & POST (Groq qwen/qwen3.8-27b + kalibrasi Looped Transformer)
    rl.js             -> Serverless Function GET & POST (PPO, SAC, TD-MPC, MBPO, BC/IQL/GAIL, pipeline ML, Rust export)
  lib/
    taxonomy.js       -> Klasifikasi person/fruit/living_other/object_non_living
    ml/               -> loopedTransformer.js & probabilisticSeg.js (probe device, 10 math priors, pre/train/post-train)
    rl/               -> environments.js, algorithms.js, imitation.js, productionOps.js, benchmark.js
  python/
    analyzer.py       -> Analisis optical flow Farneback (OpenCV + NumPy)
  rust/
    Cargo.toml        -> Crate scorer (serde_json)
    src/main.rs       -> CLI scoring berbobot & evaluasi dataset RL (mode: rl_eval)
  tests/
    motionlens.test.js-> Suite pengujian terpadu MotionLens
  hazard-bot/         -> Subproyek Vercel terpisah untuk keselamatan industri PQC + OpenCV + RL + Looped Transformer
```

## Endpoint API GET & POST

### MotionLens
- `GET /api/analyze` — Info layanan, model aktif, daftar tool, dan contoh URL.
- `GET /api/analyze?action=taxonomy&labels=person,ballpoint,apple,cat` — Klasifikasi taksonomi objek.
- `POST /api/analyze` — Analisis naratif Bahasa Indonesia + reasoning + tool calling Groq.
- `GET /api/rl?action=overview` — Daftar aksi RL dan contoh pipe ke Rust.
- `GET /api/rl?action=benchmark&seed=42` — Perbandingan PPO, SAC, TD-MPC & deteksi regresi.
- `GET /api/rl?action=train&algo=sac&seed=42` — Latih dan evaluasi satu algoritma RL.
- `GET /api/rl?action=regression&algo=ppo&seed=42` — Uji regresi kebijakan terhadap baseline.
- `GET /api/rl?action=export_rust_data&algo=sac&seed=42` — Ekspor dataset `mode: "rl_eval"` untuk Rust.
- `GET /api/rl?action=device_support` — Cek profil & kompatibilitas perangkat untuk Looped Transformer Mini.
- `GET /api/rl?action=probabilistic_seg&person=20&hand=10&motion=16` — Estimasi posterior Softmax & entropi Shannon segmentasi probabilistik.
- `POST /api/rl` (`{"action":"camera_capture",...}`) — Ingest dataset fitur kamera real-time ke pipeline pre-train → labelling → train → post-train → validasi.

## Deploy Terpisah Preview vs Production (Vercel)

Setiap proyek dikelola dan di-deploy terpisah (lingkup `not162`):

```bash
# 1. Uji lokal
node --test tests/*.test.js
cd hazard-bot && npm test && cd ..

# 2. Deploy Preview (menguji perubahan sebelum production)
vercel deploy --yes

# 3. Deploy Production
vercel deploy --prod --yes

# (Ulangi vercel deploy --yes dan vercel deploy --prod --yes di dalam folder hazard-bot/)
```

Atur environment variable di Vercel (jangan pernah hardcode di kode/repo):
- `GROQ_API_KEY` (Secret, untuk Production, Preview, Development)
- `GROQ_MODEL=qwen/qwen3.8-27b`

## Penggunaan Modul Pendukung

```bash
# Python Farneback optical flow
python python/analyzer.py video.mp4 > metrics.json

# Rust scorer standar & RL evaluation mode
cd rust
cargo run -- '{"f":[60,80,40,50],"w":[0.35,0.25,0.2,0.2]}'
curl -s "https://<preview-atau-prod-domain>/api/rl?action=export_rust_data&algo=sac" | cargo run -- -
```
