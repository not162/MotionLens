"""Layanan Python OpenCV privat (Vercel Services) untuk analisis multisensor dan verifikasi wajah + liveness."""

import base64
import hashlib
import hmac
import json
import math
import os
import sys
import time
import urllib.request

import cv2
import numpy as np
from fastapi import FastAPI, HTTPException, Request

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
if CURRENT_DIR not in sys.path:
    sys.path.insert(0, CURRENT_DIR)

from kv_cache import run_full_kv_cache_suite  # noqa: E402
from safety_core import evaluate_multisensor_safety_python  # noqa: E402
from voice_qc import screen_voice_python  # noqa: E402
from voice_9stage import PUBLIC_SLR_PROMPTS, evaluate_voice_9stage_hazard_python  # noqa: E402

_CASCADE_CLS = getattr(cv2, "CascadeClassifier", None)
if _CASCADE_CLS is not None and hasattr(cv2, "data"):
    FACE_CASCADE = _CASCADE_CLS(
        os.path.join(cv2.data.haarcascades, "haarcascade_frontalface_default.xml")
    )
    EYE_CASCADE = _CASCADE_CLS(
        os.path.join(cv2.data.haarcascades, "haarcascade_eye.xml")
    )
else:
    FACE_CASCADE = None
    EYE_CASCADE = None

app = FastAPI()


def verify_internal_signature(raw_body: bytes, request: Request) -> None:
    secret = os.environ.get("VISION_HMAC_SECRET", "").strip()
    if not secret:
        raise HTTPException(status_code=500, detail="VISION_HMAC_SECRET belum dikonfigurasi (fail-closed).")

    timestamp_str = request.headers.get("x-vision-timestamp", "")
    sig_hex = request.headers.get("x-vision-signature", "")
    try:
        ts_ms = int(timestamp_str)
    except ValueError as err:
        raise HTTPException(status_code=403, detail="Header timestamp tidak valid.") from err

    if abs(int(time.time() * 1000) - ts_ms) > 30000:
        raise HTTPException(status_code=403, detail="Timestamp permintaan vision kedaluwarsa.")

    signed_payload = f"{timestamp_str}.".encode("utf-8") + raw_body
    expected_mac = hmac.new(secret.encode("utf-8"), signed_payload, hashlib.sha256).hexdigest()
    if not hmac.compare_digest(expected_mac, sig_hex):
        raise HTTPException(status_code=403, detail="Tanda tangan HMAC permintaan vision tidak valid.")


def decode_b64_image(raw_b64: str) -> np.ndarray:
    if not isinstance(raw_b64, str) or not raw_b64.strip():
        raise ValueError("Data gambar base64 kosong.")
    payload = raw_b64.split(",", 1)[1] if "," in raw_b64 else raw_b64
    binary = base64.b64decode(payload)
    arr = np.frombuffer(binary, dtype=np.uint8)
    frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if frame is None:
        raise ValueError("Gagal mendekode buffer gambar.")
    return frame


def extract_embedding_and_face_meta(frame: np.ndarray) -> dict:
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    if FACE_CASCADE is not None:
        faces = FACE_CASCADE.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4, minSize=(48, 48))
    else:
        # OpenCV 5.x fallback: deteksi kandidat wajah YCrCb + kontur elips bertekstur (fail-closed untuk frame polos/tanpa wajah)
        ycrcb = cv2.cvtColor(frame, cv2.COLOR_BGR2YCrCb)
        skin_mask = cv2.inRange(ycrcb, np.array([30, 133, 77], dtype=np.uint8), np.array([245, 173, 127], dtype=np.uint8))
        contours, _ = cv2.findContours(skin_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        faces = []
        for cnt in contours:
            cx, cy, cw, ch = cv2.boundingRect(cnt)
            if cw >= 48 and ch >= 48 and 0.6 <= (float(cw) / float(ch)) <= 1.5:
                sub = gray[cy : cy + ch, cx : cx + cw]
                if float(np.std(sub)) >= 14.0:
                    faces.append((cx, cy, cw, ch))

    if len(faces) == 0:
        return {"ok": False, "error": "Wajah tidak terdeteksi (kemungkinan terhalang APD atau pencahayaan kurang)."}
    if len(faces) > 1:
        return {"ok": False, "error": "Terdeteksi lebih dari satu wajah; hanya satu operator yang diizinkan."}

    x, y, w, h = [int(v) for v in faces[0]]
    roi = gray[y : y + h, x : x + w]
    roi_eq = cv2.equalizeHist(cv2.resize(roi, (64, 64), interpolation=cv2.INTER_AREA))

    upper_roi = roi[0 : max(1, int(h * 0.6)), :]
    if EYE_CASCADE is not None:
        eyes = EYE_CASCADE.detectMultiScale(upper_roi, scaleFactor=1.1, minNeighbors=3, minSize=(14, 14))
    else:
        uh, uw = upper_roi.shape
        left_eye = upper_roi[int(uh * 0.2):int(uh * 0.7), int(uw * 0.15):int(uw * 0.45)]
        right_eye = upper_roi[int(uh * 0.2):int(uh * 0.7), int(uw * 0.55):int(uw * 0.85)]
        eye_count = 0
        if left_eye.size > 0 and float(np.std(left_eye)) >= 10.0:
            eye_count += 1
        if right_eye.size > 0 and float(np.std(right_eye)) >= 10.0:
            eye_count += 1
        eyes = [0] * eye_count

    gx = cv2.Sobel(roi_eq, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(roi_eq, cv2.CV_32F, 0, 1, ksize=3)
    grad_mag = cv2.magnitude(gx, gy)

    patch_intensity = cv2.resize(roi_eq.astype(np.float32), (8, 8), interpolation=cv2.INTER_AREA).flatten()
    patch_grad = cv2.resize(grad_mag, (8, 8), interpolation=cv2.INTER_AREA).flatten()
    vec = np.concatenate([patch_intensity / 255.0, patch_grad / (float(np.max(patch_grad)) + 1e-6)])
    norm = float(np.linalg.norm(vec))
    if norm > 0.0:
        vec = vec / norm

    img_h, img_w = gray.shape
    return {
        "ok": True,
        "embedding": [round(float(v), 6) for v in vec],
        "eyeCount": int(len(eyes)),
        "centerX": float((x + w / 2.0) / float(img_w)),
        "centerY": float((y + h / 2.0) / float(img_h)),
    }


def dispatch_command(req: dict) -> dict:
    cmd = req.get("command")
    if cmd == "ping":
        return {"ok": True, "opencv": cv2.__version__, "numpy": np.__version__}

    if cmd == "extract_face_embedding":
        frames_b64 = req.get("framesB64") or []
        if not frames_b64:
            return {"ok": False, "error": "Tidak ada frame yang dikirim."}
        embeddings = []
        for raw in frames_b64:
            meta = extract_embedding_and_face_meta(decode_b64_image(raw))
            if not meta["ok"]:
                return meta
            embeddings.append(np.asarray(meta["embedding"], dtype=np.float64))
        mean_vec = np.mean(embeddings, axis=0)
        norm = float(np.linalg.norm(mean_vec))
        if norm > 0.0:
            mean_vec = mean_vec / norm
        return {"ok": True, "embedding": [round(float(v), 6) for v in mean_vec]}

    if cmd == "verify_face_liveness":
        challenge_type = str(req.get("challengeType") or "blink")
        frames_b64 = req.get("framesB64") or []
        if len(frames_b64) < 3:
            return {"ok": False, "livenessPassed": False, "error": "Minimal 3 frame berurutan diperlukan untuk liveness aktif."}
        metas = []
        for raw in frames_b64:
            meta = extract_embedding_and_face_meta(decode_b64_image(raw))
            if not meta["ok"]:
                return {"ok": False, "livenessPassed": False, "error": meta["error"]}
            metas.append(meta)

        eye_counts = [m["eyeCount"] for m in metas]
        xs = [m["centerX"] for m in metas]
        x_span = max(xs) - min(xs)
        x_delta = xs[-1] - xs[0]

        liveness_passed = False
        if challenge_type == "blink":
            liveness_passed = (max(eye_counts) >= 1 and min(eye_counts) == 0)
        elif challenge_type == "turn_left":
            liveness_passed = (x_delta <= -0.04 or x_span >= 0.06)
        elif challenge_type == "turn_right":
            liveness_passed = (x_delta >= 0.04 or x_span >= 0.06)

        if not liveness_passed:
            return {"ok": True, "livenessPassed": False, "error": f"Tantangan liveness '{challenge_type}' belum terpenuhi."}

        mean_vec = np.mean([np.asarray(m["embedding"], dtype=np.float64) for m in metas], axis=0)
        norm = float(np.linalg.norm(mean_vec))
        if norm > 0.0:
            mean_vec = mean_vec / norm
        return {"ok": True, "livenessPassed": True, "challengeType": challenge_type, "embedding": [round(float(v), 6) for v in mean_vec]}

    if cmd == "analyze_multisensor_frames":
        frames_b64 = req.get("framesB64") or []
        if len(frames_b64) < 2:
            return {"ok": False, "error": "Minimal 2 frame diperlukan untuk analisis optical flow multisensor."}
        prev_gray = None
        flow_mags = []
        divergences = []
        h_grid, w_grid = 240, 320
        yy, xx = np.mgrid[0:h_grid, 0:w_grid].astype(np.float32)
        rx, ry = xx - (w_grid / 2.0), yy - (h_grid / 2.0)
        rnorm = np.sqrt(rx * rx + ry * ry) + 1e-6
        ux, uy = rx / rnorm, ry / rnorm

        for raw in frames_b64:
            resized = cv2.resize(decode_b64_image(raw), (w_grid, h_grid), interpolation=cv2.INTER_AREA)
            gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
            if prev_gray is not None:
                flow = cv2.calcOpticalFlowFarneback(prev_gray, gray, None, 0.5, 3, 15, 3, 5, 1.2, 0)
                mag, _ = cv2.cartToPolar(flow[..., 0], flow[..., 1])
                flow_mags.append(float(np.mean(mag)))
                divergences.append(float(np.mean(flow[..., 0] * ux + flow[..., 1] * uy)))
            prev_gray = gray

        mean_mag = float(np.mean(flow_mags))
        mean_div = float(np.mean(divergences))
        mag_jitter = float(np.std(flow_mags)) if len(flow_mags) > 1 else 0.0

        # Segmentasi semantik deterministik tingkat piksel (ISO/TS 15066 zona gerak vs person/skin)
        last_bgr = cv2.resize(decode_b64_image(frames_b64[-1]), (w_grid, h_grid), interpolation=cv2.INTER_AREA)
        ycrcb = cv2.cvtColor(last_bgr, cv2.COLOR_BGR2YCrCb)
        skin_mask = cv2.inRange(ycrcb, np.array([0, 133, 77], dtype=np.uint8), np.array([255, 173, 127], dtype=np.uint8)) > 0
        motion_mask = mag >= 0.75
        total_px = float(w_grid * h_grid)
        person_only_px = int(np.sum(skin_mask & (~motion_mask)))
        motion_px = int(np.sum(motion_mask))
        bg_px = int(w_grid * h_grid) - person_only_px - motion_px
        bg_frac = max(1e-4, bg_px / total_px)
        person_frac = max(1e-4, person_only_px / total_px)
        motion_frac = max(1e-4, motion_px / total_px)

        # Posterior Softmax segmentasi probabilistik + entropi Shannon
        tau = 1.15
        logits = [
            math.log(bg_frac) / tau,
            (math.log(person_frac) + person_frac * 2.1) / tau,
            (math.log(motion_frac) + motion_frac * 1.5) / tau,
        ]
        max_z = max(logits)
        exps = [math.exp(max(-25.0, min(25.0, z - max_z))) for z in logits]
        sum_exp = sum(exps) or 1.0
        probs = [e / sum_exp for e in exps]
        norm_entropy = max(0.0, min(1.0, -sum(max(1e-9, p) * math.log(max(1e-9, p)) for p in probs) / math.log(3.0)))
        sorted_probs = sorted(probs, reverse=True)
        conf_margin = max(0.0, min(1.0, sorted_probs[0] - sorted_probs[1]))

        intent_label = "approaching_hazard" if (mean_div > 0.35 and mean_mag > 1.2) else ("retreating" if (mean_div < -0.35 and mean_mag > 1.0) else "stationary")
        stress_score = min(1.0, (mean_mag * 0.12) + (mag_jitter * 0.25))
        emotion_label = "panicked" if stress_score >= 0.85 else ("stressed" if stress_score >= 0.70 else "calm")
        collision_risk = min(1.0, max(0.0, (mean_mag * 0.15) + max(0.0, mean_div * 0.4)))

        return {
            "ok": True,
            "metrics": {
                "meanFlowMagnitude": round(mean_mag, 4),
                "radialDivergence": round(mean_div, 4),
                "collisionRiskEstimate": round(collision_risk, 4),
                "emotion": {"label": emotion_label, "stressScore": round(stress_score, 4)},
                "intent": {"label": intent_label},
                "semanticSegmentation": {
                    "modelType": "deterministic_flow_skin",
                    "palette": {
                        "background": "#475569",
                        "person": "#22c55e",
                        "motion_active": "#ef4444",
                    },
                    "ratios": {
                        "backgroundPct": round((bg_px / total_px) * 100.0, 2),
                        "personPct": round((person_only_px / total_px) * 100.0, 2),
                        "motionActivePct": round((motion_px / total_px) * 100.0, 2),
                    },
                    "probabilisticSegmentation": {
                        "temperature": tau,
                        "classPosteriors": {
                            "background": round(probs[0], 4),
                            "person": round(probs[1], 4),
                            "motion_active": round(probs[2], 4),
                        },
                        "normalizedEntropy": round(norm_entropy, 4),
                        "confidenceMargin": round(conf_margin, 4),
                    },
                },
            },
        }

    return {"ok": False, "error": f"Perintah vision tidak dikenal: {cmd}"}


@app.post("/dispatch")
async def handle_dispatch(request: Request):
    raw_body = await request.body()
    verify_internal_signature(raw_body, request)
    payload = await request.json()
    return dispatch_command(payload)


def _call_internal_binding(env_key: str, path: str, payload: dict | None = None) -> dict:
    base_url = os.environ.get(env_key, "").strip()
    if not base_url:
        return {"called": False, "reason": f"Binding {env_key} belum aktif."}
    url = base_url.rstrip("/") + path
    body = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(
        url,
        data=body,
        method="POST" if payload is not None else "GET",
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=8) as resp:
            return {"called": True, "status": resp.status, "data": json.loads(resp.read().decode("utf-8"))}
    except Exception as err:
        return {"called": True, "error": str(err)}


@app.get("/api/hazard/health")
async def hazard_python_health():
    return {
        "ok": True,
        "primaryArchitecture": "Python FastAPI + Rust Safety/KV Core + Golang API/AI Oversight",
        "runtime": "python-fastapi",
        "opencvVersion": cv2.__version__,
        "bindingsConfigured": {
            "rustCore": bool(os.environ.get("RUST_CORE_INTERNAL_URL")),
            "goAi": bool(os.environ.get("GO_AI_INTERNAL_URL")),
        },
        "kvMethods": ["Ada-KV", "DMS", "EchoKV", "Sim-LLM", "KVLink"],
    }


@app.post("/api/hazard/evaluate")
async def hazard_evaluate_python_rust(request: Request):
    raw = await request.body()
    body = json.loads(raw.decode("utf-8")) if raw.strip() else {}
    locale = str(body.get("locale", "id"))
    telemetry = body.get("telemetry") or body

    py_safety = evaluate_multisensor_safety_python(telemetry, locale=locale)
    rust_sync = _call_internal_binding(
        "RUST_CORE_INTERNAL_URL",
        "/api/rust/hazard/evaluate",
        {"telemetry": telemetry, "locale": locale},
    )
    kv_suite = run_full_kv_cache_suite(
        {
            "taskSummary": f"hazard_eval:{py_safety['state']}:{locale}",
            **(body.get("kvConfig") or {}),
        }
    )

    return {
        "runtime": "python+rust",
        "safetyStatus": py_safety,
        "rustVerification": rust_sync,
        "kvCacheSuite": kv_suite,
    }


@app.post("/api/hazard/voice")
async def hazard_voice_python_rust(request: Request):
    raw = await request.body()
    body = json.loads(raw.decode("utf-8")) if raw.strip() else {}
    locale = str(body.get("locale", "id"))
    voice_qc = screen_voice_python(
        transcript=body.get("transcript") or body.get("text", ""),
        acoustic=body.get("acoustic"),
        hint_locale=locale,
        strict_en_id_only=bool(body.get("strictEnIdOnly", False)),
    )
    telemetry = {
        "timestampMs": int(time.time() * 1000),
        "sensorOnline": True,
        "collision": body.get("collision") or {"distanceMeters": 3.4},
        "voice": voice_qc,
        "faceMetrics": body.get("faceMetrics") or {},
        "handMetrics": body.get("handMetrics") or {},
    }
    py_safety = evaluate_multisensor_safety_python(telemetry, locale=locale)
    rust_sync = _call_internal_binding(
        "RUST_CORE_INTERNAL_URL",
        "/api/rust/voice/qc",
        {
            "transcript": voice_qc["transcript"],
            "acoustic": voice_qc["signal"],
            "strictEnIdOnly": bool(body.get("strictEnIdOnly", False)),
        },
    )
    return {
        "runtime": "python+rust",
        "voiceQc": voice_qc,
        "safetyStatus": py_safety,
        "rustCrossCheck": rust_sync,
    }


@app.get("/api/hazard/kv-benchmark")
async def hazard_kv_benchmark():
    py_kv = run_full_kv_cache_suite({"taskSummary": "hazardbot-edge-kv-benchmark"})
    rust_kv = _call_internal_binding("RUST_CORE_INTERNAL_URL", "/api/rust/kv", {"mode": "kv_suite"})
    go_kv = _call_internal_binding("GO_AI_INTERNAL_URL", "/api/go/kv-optimize", {"taskSummary": "hazardbot-edge-kv-benchmark"})
    return {
        "runtime": "python+rust+go",
        "pythonKv": py_kv,
        "rustKv": rust_kv,
        "goKv": go_kv,
    }


@app.post("/api/hazard/kv-optimize")
async def hazard_kv_optimize(request: Request):
    raw = await request.body()
    body = json.loads(raw.decode("utf-8")) if raw.strip() else {}
    py_kv = run_full_kv_cache_suite(body)
    rust_kv = _call_internal_binding("RUST_CORE_INTERNAL_URL", "/api/rust/kv", {"mode": "kv_suite", **body})
    return {
        "runtime": "python+rust",
        "pythonKv": py_kv,
        "rustKv": rust_kv,
    }


@app.get("/api/hazard/slr-search")
async def hazard_slr_search(q: str = "", dataset: str = "ALL"):
    ql = q.strip().lower()
    ds = dataset.strip().upper()
    items = [
        r for r in PUBLIC_SLR_PROMPTS
        if (ds in ("ALL", "") or r["dataset"] == ds)
        and (not ql or all(tok in f"{r['id']} {r['dataset']} {r['text']} {r['indonesiaEquivalent']}".lower() for tok in ql.split()))
    ]
    return {"runtime": "python-fastapi", "query": q, "datasetFilter": ds, "totalMatches": len(items), "items": items}


@app.post("/api/hazard/voice-9stage")
@app.get("/api/hazard/voice-9stage")
async def hazard_voice_9stage(request: Request):
    body = {}
    if request.method == "POST":
        raw = await request.body()
        body = json.loads(raw.decode("utf-8")) if raw.strip() else {}
    else:
        body = dict(request.query_params)
    py_res = evaluate_voice_9stage_hazard_python(body)
    rust_sync = _call_internal_binding("RUST_CORE_INTERNAL_URL", "/api/rust/voice/9stage", body)
    return {
        **py_res,
        "rustCrossCheck": rust_sync,
    }
