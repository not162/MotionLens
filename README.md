# MotionLens & HazardBot

**MotionLens** adalah aplikasi web visi komputer *client-side* untuk menganalisis kualitas gerak, melacak kecepatan tangan, mendeteksi objek (Manusia, Buah, Hidup Lain, Benda Mati), menghitung segmentasi semantik deterministik `80×60`, serta mengekspor laporan (JSON, CSV, PDF) dan menjalankan benchmark akurasi terukur — dijalankan di dalam **Web Worker** dengan **Cache Storage model**. Utilitas **Uji Layar** (*dead/stuck pixel*) dipisahkan ke halaman mandiri `/uji-layar.html`.

Di balik layar, orkestrasi tri-runtime **Python OpenCV/NumPy** (`python/analyzer.py` & `python/gpt4_looped_engine.py`), **Rust Bridge** (`rust/src/main.rs` + `lib/bridge/rustBridge.js`), dan **Golang Resilience & Inter-Data Bridge** (`go/main.go` + `lib/bridge/goBridge.js`) menjalankan arsitektur gabungan **Looped Transformer Mini + GPT-4 Mini (`lib/ml/gpt4LoopedHybrid.js`)** dengan Golang berfokus khusus pada **latency, retensi, fallback, garbage collector untuk menangani degradasi token AI, dan bridge antar data**. Antarmuka pengguna publik menggunakan **Light Theme Only** secara konsisten tanpa panel internal atau dokumentasi teknis tambahan di UI.

## Dokumentasi Metrik & Istilah

- **Skor Kualitas Gerak (`0–100`)**: Rata-rata berbobot $\text{Skor} = \frac{w_1 F_1 + w_2 F_2 + w_3 F_3 + w_4 F_4}{\sum w_i}$ dengan 4 fitur `[0..100]`: **F1 Aktivitas** ($\min(100, \bar{m} \times 5)$), **F2 Kehalusan** ($\max(0, 100 - \overline{|\Delta m|} \times 10)$), **F3 Variasi Objek** ($\min(100, \text{kelas unik} \times 20)$), dan **F4 Aktivitas Tangan** (proporsi sampel bertangan `%`). Rentang: `0–30` (minim/statis), `31–60` (sedang), `61–80` (tinggi & terkontrol), `81–100` (tinggi, halus, kaya objek & interaksi tangan).
- **Satuan Kecepatan**:
  - **Browser (MediaPipe Hands)**: **`unit-norm/frame`** (perpindahan Euclidean landmark pergelangan indeks `0` pada ruang `[0..1]×[0..1]`, maks. diagonal `1.414`) dan **`unit-norm/detik`** (dibagi selang waktu antar-frame `Δt` agar konsisten di 15–60 FPS).
  - **Python OpenCV (`python/analyzer.py`)**: **`px/frame`** (rata-rata magnitudo optical flow Farneback pada grid `320×240`).
- **Arti "Deterministik"**: Grid segmentasi semantik `80×60` dihitung oleh aturan matematis tetap (delta RGB $\ge 14$, jarak warna tepi-ke-inti bounding box, dan kerangka tangan) tanpa faktor acak (*seed-invariant* — masukan piksel identik selalu memberi mask identik). Layer probabilistik (Softmax + entropi Shannon) hanya berjalan di belakang layar untuk kalibrasi bobot.
- **Penjelasan "RL (Reinforcement Learning)"**: Istilah RL pada dokumentasi teknis & endpoint `/api/rl` merujuk pada modul **kalibrasi bobot dan evaluasi kebijakan adaptif** (`PPO`, `SAC`, `TD-MPC`, `World-Model MBPO`, `BC/IQL/GAIL`, `Bootstrapped-SAC`) yang bekerja otomatis di belakang layar untuk menyelaraskan penilaian dan keselamatan; modul ini sengaja tidak ditampilkan pada UI pengguna publik.

## Fitur Utama MotionLens

- **Deteksi Menyeluruh Kamera (Objek, Wajah, Mata, Hidung, Mimik, Tangan, 5 Jari & Pattern Recognition)**:
  - **Objek Menyeluruh (`worker/vision-worker.js`)**: `COCO-SSD` (hingga `25` objek, `minScore 0.25`) + sapuan multi-zona `MobileNet` ROI (ROI Tangan, Tengah, dan 4 kuadran bingkai kamera) mendeteksi Manusia, Buah, Hidup Lain, dan Benda Mati di seluruh cakupan kamera.
  - **Wajah, Mata, Hidung & Mimik Wajah (`@mediapipe/face_mesh@0.4.1633559619`)**: Eksekusi berurutan dengan lock WASM tunggal bersama MediaPipe Hands untuk memantau kontur mata + EAR (*Eye Aspect Ratio* / kedip), batang & ujung hidung, rasio bibir & senyum (`Tersenyum / Senang`, `Terkejut / Mulut Terbuka`, `Cemberut / Fokus Ketat`, `Berkedip / Mengantuk`, `Netral`).
  - **Tangan, 5 Jari, Gerakan & Pattern Recognition**: Klasifikasi status 5 jari (`Ibu`, `Tlj`, `Tgh`, `Mns`, `Klk`), pinch, postur (`Kepalan`, `Menunjuk 1 Jari`, `Peace 2 Jari`, `5 Jari Terbuka`), lintasan pergelangan (*wrist trail*), serta pengenal pola temporal (`Melambai / Osilasi Tangan`, `Interaksi Manipulasi Benda`, `Isyarat Ekspresif Aktif`, `Gerak Cepat / Impuls`, `Aktivitas Terkontrol`, `Statis`).
  - **Arsitektur Polyglot Vercel Services (Golang API & AI + Rust Core + Python FastAPI + 5 Optimasi KV Cache)**:
    - **Golang API & AI (`go-ai/`, `go/`)**: Server HTTP Go utama (`/api/analyze`, `/api/go/analyze`, `/api/kv/benchmark`, `/api/go/oversight`) yang memanggil Groq `qwen/qwen3.8-27b` (reasoning + multi-round function calling), melakukan GC & fallback resiliensi, serta menjalankan 5 algoritma optimasi KV Cache sebelum/saat inferensi AI.
    - **Rust Core (`rust-service/`, `hazard-bot/rust-core/`, `rust/`)**: Layanan standalone Rust (`/api/rust/kv`, `/api/rust/hazard/evaluate`, `/api/rust/voice/qc`, `/api/rust/score`) untuk evaluasi keselamatan ISO/TS 15066 + IEC 61508, filter suara QC dialek, target kontrol humanoid, FNV-1a checksum, dan kernel 5 metode KV Cache.
    - **Python FastAPI & PyTorch/OpenCV (`py-service/`, `hazard-bot/vision/`, `python/`)**: Layanan utama Python OpenCV optical flow, face liveness, pelatih Behavior Cloning CSV humanoid, dan mesin komputasi KV Cache (`/api/py/kv-benchmark`, `/api/hazard/evaluate`, `/api/hazard/voice`, `/api/hazard/kv-benchmark`) yang terhubung via Vercel Service Bindings ke Rust Core dan Golang AI.
    - **5 Optimasi KV Cache Terintegrasi (Ada-KV, DMS 8x, EchoKV, Sim-LLM, KVLink)**:
      1. **Ada-KV** (`Adaptive Budget Allocation`): mengalokasikan budget eviksi KV secara adaptif per *attention head* berdasarkan batas atas loss teoretis L1 dan entropi atensi.
      2. **DMS** (`Dynamic Memory Sparsification`): jadwal sparsifikasi 1K langkah (*1K training steps*) mencapai rasio kompresi memori **8×** untuk jalur *reasoning* panjang.
      3. **EchoKV**: menjatuhkan bagian KV cache mirip lintas/dalam layer dan merekonstruksinya *on-demand* via *cosine similarity* tanpa mengubah bobot proyeksi model (*full-cache reversible*).
      4. **Sim-LLM**: penggunaan ulang KV cache *layer* teratas lintas-tugas pada server *edge* via **SimHash LSH + Cosine Similarity** (hingga **+39.4%** *throughput* & **-34.6%** memori).
      5. **KVLink**: menyambung segmen KV cache terprakomputasi independen memakai *trainable link tokens* & penyelarasan ulang posisi **RoPE** global tanpa tabrakan posisi.
- **Jembatan Rust Terpadu (`rust/src/main.rs`, `lib/bridge/rustBridge.js`, `api/bridge.js`)**: Mendukung 4 mode jembatan (`python_to_training`, `cv_to_scoring`, `training_to_ai`, `accuracy_benchmark`) plus `rl_eval` dan scoring standar; otomatis memakai biner native Rust bila tersedia (`MOTIONLENS_RUST_BIN` / `rust/target/release/scorer`) atau fallback spesifikasi identik dengan checksum `fnv1a-*`.
- **Keamanan Endpoint Groq (`api/analyze.js`, `lib/security/rateLimiter.js`)**: Tidak ada API key di klien (`GROQ_API_KEY` hanya di server env Vercel), validasi ketat `Content-Type: application/json` (`415`) & ukuran `32 KB` (`413`), sensor secret pada pesan galat, security headers (`X-Content-Type-Options: nosniff`), dan pembatasan laju sliding-window + burst guard (`12 req/menit`, `5 req/10 detik`, `HTTP 429` + header `X-RateLimit-*` & `Retry-After`, serta dukungan Upstash Redis REST opsional).
- **Ekspor Laporan & Benchmark Akurasi (`index.html`, `lib/benchmark/accuracy.js`)**: Ekspor laporan **JSON**, **CSV** (dengan satuan kecepatan eksplisit), serta **Cetak / PDF**, ditambah benchmark akurasi terukur (Pixel Accuracy, Mean IoU `80×60`, Taksonomi Precision/Recall/F1, dan paritas Score MAE/RMSE Python–Rust–CV).
- **Pemisahan Utilitas Uji Layar (`uji-layar.html`)**: Halaman mandiri 5 warna (Merah, Hijau, Biru, Putih, Hitam) untuk pemeriksaan *dead/stuck pixel* dan *backlight bleeding*.
- **Penguatan Deteksi Objek Real-Time dengan Deep Learning & Pattern Recognition (`worker/vision-worker.js`, `python/dl_pattern_detector.py`, `lib/ml/deepPatternDetector.js`)**:
  - **Web Worker Real-Time**: Mengekstrak 32-D *Deep CNN Appearance Embedding* dari layer konvolusi `MobileNet`, mencocokkan track lintas-frame memakai gabungan IoU + *Cosine Similarity*, melakukan *velocity-based occlusion/blur recovery* untuk memulihkan objek yang sempat berkedip hilang, menempelkan tag pola objek (`Dalam Genggaman`, `Mendekat`, `Bergerak Cepat`, `Terpulihkan Pola`, `Stabil`), dan menekan duplikasi kotak dengan *Class-Aware Soft-NMS*.
  - **PyTorch & Node Serverless**: `DeepPatternRefinerNet` (`torch.nn` SE-Channel Attention + LayerNorm + GELU) serta *Co-Occurrence Pattern Graph* memvalidasi ulang skor kepercayaan & konteks interaksi objek–tangan–wajah lewat `/api/rl?action=deep_pattern` dan `/api/bridge?action=deep_pattern`.
- **Voice Detection (EN/ID), QC Worker Filter Dialek (Jawa/Sunda/Daerah), Pipeline 6-Tahap + RL, & Dataset CSV Humanoid**:
  - **Voice + QC Worker (`worker/qc-voice-worker.js`, `lib/voice/qcVoiceFilter.js`)**: Mendeteksi suara *real-time* Bahasa Inggris (`en`) dan Bahasa Indonesia (`id`), menyaring audio berkualitas rendah (RMS/SNR dB), serta mengidentifikasi/menyaring dialek **Jawa** (`jv-ngoko`/`jv-krama`), **Sunda** (`su-lemes`/`su-loma`), dan **Indonesia berdialek** (`Betawi`, `Medan`, `Timur`, `Makassar`) — menormalisasi perintah keselamatan sambil dapat mengkarantina obrolan dialek pada mode *strict*.
  - **Pipeline 6-Tahap + RL (`lib/voice/voicePipeline.js`)**: Menjalankan `Pre-Train` (contrastive acoustic priors) → `Label Text` (korpus + ingest real-time) → `Train` (Softmax 2-head Cosine LR) → `Post-Training` (DPO safety + Temperature Scaling) → `Validation` (audit Rust Bridge) → `RL` (`VoiceMultimodalSafetyEnv` untuk bobot fusi suara + tangan + wajah).
  - **Fusi HazardBot & Dataset CSV Humanoid (`lib/robotics/humanoidCsvLogger.js`, `python/humanoid_csv_trainer.py`)**: Menghubungkan suara *real-time* dengan kecepatan tangan, ekspresi wajah (`EAR`/`MAR`/`noseX`/`noseY`), dan keselamatan `HazardBot` (`/api/voice/evaluate`), serta mengekspor **CSV RFC 4180** (`target_arm_speed_scale`, `target_gripper_compliance`, `target_head_yaw_norm`) untuk pelatihan robotika humanoid menggunakan PyTorch Behavior Cloning (`python/humanoid_csv_trainer.py`).
- **YOLO Ultralytics Pre-Processing & Train-Labelling Segmentasi (`python/yolo_preproc.py`, `lib/cv/yoloPreproc.js`, `lib/ml/segLabelTrainer.js`)**:
  - **Pre-Processing Deteksi (`ultralytics 8.4+` / Web Worker)**: Adaptive Gamma + LAB CLAHE + Bilateral Denoise + Ultralytics `LetterBox 640×640 stride=32` (`pad=114`) sebelum deteksi gambar untuk meningkatkan kontras di kondisi pencahayaan redup atau silau, plus menghasilkan poligon ternormalisasi format **Ultralytics YOLO Seg (`.txt`)**.
  - **Improved RL & Train-Labelling Segmentasi (`lib/rl/algorithms.js`, `lib/rl/environments.js`, `lib/ml/segLabelTrainer.js`)**: Penjadwalan *Cosine LR Annealing*, *Normalized GAE*, *TD-Priority Weighting*, serta `VisionSegCalibratorRL` untuk mengoptimalkan gerbang kepercayaan, suhu softmax, dan parameter CLAHE; menyaring sampel `HUMAN_VERIFIED`, `AUTO_VERIFIED`, dan antrean `NEEDS_REVIEW`, lalu melatih kalibrasi 7 kelas segmentasi (split Train 80% / Val 20%) dengan evaluasi `valMeanIoU`, `valMeanDice`, dan verifikasi Rust.

## Struktur Proyek

```text
motionlens/
  index.html          -> UI MotionLens (Web Worker, Cache Model, Ekspor JSON/CSV/PDF, Benchmark Akurasi, Dokumentasi Metrik)
  uji-layar.html      -> Halaman utilitas terpisah untuk uji layar (dead pixel, stuck pixel, backlight bleeding)
  sw.js               -> Service Worker cache shell & pustaka CDN terkunci (tanpa caching /api/*)
  worker/
    vision-worker.js    -> Web Worker inferensi TF.js + segmentasi deterministik 80x60 + Cache Storage bobot model
    qc-voice-worker.js  -> Web Worker QC sinyal audio & penyaring dialek (EN/ID/Jawa/Sunda/Dialek ID)
  package.json          -> {"name":"motionlens","private":true,"type":"module"}
  api/
    analyze.js        -> Serverless Function GET & POST (Groq qwen/qwen3.8-27b + Rate Limiter + Rust AI Bridge)
    bridge.js         -> Unified Rust Bridge endpoint (Python -> Rust -> Training/AI/CV & Benchmark Akurasi)
    rl.js             -> Endpoint backend kalibrasi adaptif / Reinforcement Learning & pipeline Looped Transformer
  lib/
    taxonomy.js       -> Klasifikasi person/fruit/living_other/object_non_living
    bridge/           -> rustBridge.js (native Rust subprocess + identik specification engine)
    voice/            -> qcVoiceFilter.js & voicePipeline.js (QC dialek + 6-Stage ML + VoiceMultimodalSafetyEnv RL)
    robotics/         -> humanoidCsvLogger.js (capture wajah/tangan/gerak/suara ke CSV RFC 4180)
    benchmark/        -> accuracy.js (benchmark mIoU 80x60, MAE/RMSE, Precision/Recall/F1, paritas)
    security/         -> rateLimiter.js (sliding-window, burst guard, header X-RateLimit-*, sensor secret)
    ml/               -> loopedTransformer.js & probabilisticSeg.js (probe device, 10 math priors, pre/train/post-train)
    rl/               -> environments.js, algorithms.js, imitation.js, productionOps.js, benchmark.js
  python/
    analyzer.py       -> Analisis optical flow Farneback (OpenCV + NumPy) + flag --bridge-rust
    yolo_preproc.py   -> Pre-processing Ultralytics YOLO (Gamma, CLAHE, LetterBox 640x640) & ekspor label segmen .txt
    dl_pattern_detector.py -> Jaringan PyTorch SE-Attention + Pattern Recognition Soft-NMS
    humanoid_csv_trainer.py -> Pelatih PyTorch Behavior Cloning dari dataset CSV multimodal humanoid
    gpt4_looped_engine.py -> Mesin Python Looped Transformer Mini + GPT-4 Mini
  rust/
    Cargo.toml        -> Crate motionlens_bridge / binary scorer (serde_json)
    src/main.rs       -> Core bridge Rust (python_to_training, cv_to_scoring, training_to_ai, accuracy_benchmark, rl_eval)
  tests/
    motionlens.test.js-> Suite pengujian terpadu MotionLens
  hazard-bot/         -> Subproyek Vercel terpisah untuk keselamatan industri PQC + OpenCV + Rust Bridge + Rate Limiter
```

## Endpoint API GET & POST

### MotionLens
- `GET /api/analyze` — Info layanan, model aktif, daftar 4 tool, definisi metrik, dan status keamanan/rate limit.
- `GET /api/analyze?action=taxonomy&labels=person,ballpoint,apple,cat` — Klasifikasi taksonomi objek.
- `POST /api/analyze` — Analisis naratif Bahasa Indonesia + reasoning + tool calling Groq (tervalidasi Rust bridge + rate limit 12 req/menit).
- `GET /api/bridge?action=overview` — Info jembatan terpadu Rust ↔ Python ↔ Training ↔ AI ↔ CV.
- `GET /api/bridge?action=accuracy_benchmark` — Jalankan benchmark akurasi terukur (`meanIoU`, `scoreMae`, `f1Score`).
- `GET /api/bridge?action=python_to_training&activity=64&smoothness=86&frames=120` — Simulasi penyambungan metrik Python ke kalibrasi training.
- `POST /api/bridge` — Eksekusi mode `python_to_training`, `cv_to_scoring`, `training_to_ai`, atau `accuracy_benchmark`.
- `GET /api/rl?action=overview` — Penjelasan & daftar endpoint kalibrasi adaptif belakang layar.
- `GET /api/rl?action=benchmark&seed=42` — Perbandingan PPO, SAC, TD-MPC & deteksi regresi.
- `GET /api/rl?action=train&algo=sac&seed=42` — Latih dan evaluasi satu algoritma RL.
- `GET /api/rl?action=regression&algo=ppo&seed=42` — Uji regresi kebijakan terhadap baseline.
- `GET /api/rl?action=export_rust_data&algo=sac&seed=42` — Ekspor dataset `mode: "rl_eval"` untuk Rust.
- `GET /api/rl?action=device_support` — Cek profil & kompatibilitas perangkat untuk Looped Transformer Mini.
- `GET /api/rl?action=probabilistic_seg&person=20&hand=10&motion=16` — Estimasi posterior Softmax & entropi Shannon segmentasi probabilistik.
- `GET /api/rl?action=yolo_preproc&luma=84&std=31` — Simulasi/eksekusi pre-processing YOLO Ultralytics (Gamma, CLAHE, LetterBox 640×640).
- `GET /api/rl?action=seg_labelling&epochs=16&seed=42` — Jalankan pipeline lengkap YOLO Pre-Processing → RL VisionSeg Calibration → Train-Labelling Segmentasi (`valMeanIoU`, `valMeanDice`, format `.txt`) & verifikasi Rust.
- `GET /api/rl?action=voice_qc&text=mandheg+ojo+maju` — Evaluasi QC Worker suara (EN/ID + filter dialek Jawa/Sunda/daerah).
- `GET /api/rl?action=voice_pipeline&epochs=32&episodes=36` — Jalankan pipeline 6-tahap suara (`pretrain`, `labelText`, `train`, `postTraining`, `validation`, `rl`).
- `GET /api/rl?action=humanoid_csv&format=csv` — Unduh dataset CSV multimodal (wajah + tangan + gerak + suara) untuk pelatihan robotika humanoid.
- `POST /api/rl` (`{"action":"camera_capture",...}`) — Ingest dataset fitur kamera + suara real-time ke pipeline pre-train → train-labelling segmentasi → post-train & pencatat CSV humanoid.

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
# Python Farneback optical flow + mode JSON siap-bridge Rust
python python/analyzer.py video.mp4 > metrics.json
python python/analyzer.py video.mp4 --bridge-rust | node lib/bridge/rustBridge.js

# Rust bridge (bila toolchain cargo terpasang)
cd rust
cargo run -- '{"f":[60,80,40,50],"w":[0.35,0.25,0.2,0.2]}'
curl -s "https://<preview-atau-prod-domain>/api/rl?action=export_rust_data&algo=sac" | cargo run -- -
```
