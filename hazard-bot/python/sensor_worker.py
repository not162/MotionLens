#!/usr/bin/env python3
"""Worker lokal OpenCV untuk analisis multisensor (collision/intent/emotion) dan verifikasi wajah + liveness.
Berjalan sebagai subproses di bawah Node.js melalui protokol JSON-lines via stdin/stdout.
"""

import base64
import json
import math
import os
import sys

import cv2
import numpy as np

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


def decode_b64_image(raw_b64: str) -> np.ndarray:
    """Mendekode gambar JPEG/PNG base64 (dengan atau tanpa prefix data URL) menjadi frame BGR."""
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
    """Mendeteksi tepat satu wajah, mengekstrak vektor embedding ternormalisasi 128-dim dan metrik mata."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    if FACE_CASCADE is not None:
        faces = FACE_CASCADE.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=4,
            minSize=(48, 48),
        )
    else:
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
        return {"ok": False, "error": "Terdeteksi lebih dari satu wajah; hanya satu operator yang diizinkan di depan kamera."}

    x, y, w, h = [int(v) for v in faces[0]]
    roi = gray[y : y + h, x : x + w]
    roi_eq = cv2.equalizeHist(cv2.resize(roi, (64, 64), interpolation=cv2.INTER_AREA))

    # Deteksi mata pada bagian atas ROI wajah untuk mendukung pemeriksaan kedip (liveness).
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

    # Fitur intensitas 8x8 + magnitudo gradien Sobel 8x8 -> 128 dimensi, lalu normalisasi L2.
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
    center_x = (x + w / 2.0) / float(img_w)
    center_y = (y + h / 2.0) / float(img_h)

    return {
        "ok": True,
        "embedding": [round(float(v), 6) for v in vec],
        "eyeCount": int(len(eyes)),
        "centerX": float(center_x),
        "centerY": float(center_y),
    }


def handle_extract_face_embedding(req: dict) -> dict:
    frames_b64 = req.get("framesB64") or []
    if not frames_b64:
        return {"ok": False, "error": "Tidak ada frame yang dikirim."}

    embeddings = []
    for raw in frames_b64:
        frame = decode_b64_image(raw)
        meta = extract_embedding_and_face_meta(frame)
        if not meta["ok"]:
            return meta
        embeddings.append(np.asarray(meta["embedding"], dtype=np.float64))

    mean_vec = np.mean(embeddings, axis=0)
    norm = float(np.linalg.norm(mean_vec))
    if norm > 0.0:
        mean_vec = mean_vec / norm

    return {
        "ok": True,
        "embedding": [round(float(v), 6) for v in mean_vec],
    }


def handle_verify_face_liveness(req: dict) -> dict:
    challenge_type = str(req.get("challengeType") or "blink")
    frames_b64 = req.get("framesB64") or []
    if len(frames_b64) < 3:
        return {"ok": False, "livenessPassed": False, "error": "Minimal 3 frame berurutan diperlukan untuk verifikasi liveness aktif."}

    metas = []
    for raw in frames_b64:
        frame = decode_b64_image(raw)
        meta = extract_embedding_and_face_meta(frame)
        if not meta["ok"]:
            return {"ok": False, "livenessPassed": False, "error": meta["error"]}
        metas.append(meta)

    eye_counts = [m["eyeCount"] for m in metas]
    xs = [m["centerX"] for m in metas]
    x_span = max(xs) - min(xs)
    x_delta = xs[-1] - xs[0]

    liveness_passed = False
    if challenge_type == "blink":
        # Memastikan ada transisi mata terbuka (>=1) dan tertutup (0) dalam rangkaian frame.
        liveness_passed = (max(eye_counts) >= 1 and min(eye_counts) == 0)
    elif challenge_type == "turn_left":
        liveness_passed = (x_delta <= -0.04 or x_span >= 0.06)
    elif challenge_type == "turn_right":
        liveness_passed = (x_delta >= 0.04 or x_span >= 0.06)

    if not liveness_passed:
        return {
            "ok": True,
            "livenessPassed": False,
            "error": f"Tantangan liveness aktif '{challenge_type}' belum terpenuhi.",
        }

    # Rata-ratakan embedding wajah yang konsisten antar frame.
    mean_vec = np.mean([np.asarray(m["embedding"], dtype=np.float64) for m in metas], axis=0)
    norm = float(np.linalg.norm(mean_vec))
    if norm > 0.0:
        mean_vec = mean_vec / norm

    return {
        "ok": True,
        "livenessPassed": True,
        "challengeType": challenge_type,
        "embedding": [round(float(v), 6) for v in mean_vec],
    }


def handle_analyze_multisensor_frames(req: dict) -> dict:
    frames_b64 = req.get("framesB64") or []
    if len(frames_b64) < 2:
        return {"ok": False, "error": "Minimal 2 frame diperlukan untuk analisis optical flow multisensor."}

    prev_gray = None
    flow_mags = []
    divergences = []

    h_grid, w_grid = 240, 320
    yy, xx = np.mgrid[0:h_grid, 0:w_grid].astype(np.float32)
    cx, cy = w_grid / 2.0, h_grid / 2.0
    rx = xx - cx
    ry = yy - cy
    rnorm = np.sqrt(rx * rx + ry * ry) + 1e-6
    ux, uy = rx / rnorm, ry / rnorm

    for raw in frames_b64:
        frame = decode_b64_image(raw)
        resized = cv2.resize(frame, (w_grid, h_grid), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
        if prev_gray is not None:
            flow = cv2.calcOpticalFlowFarneback(prev_gray, gray, None, 0.5, 3, 15, 3, 5, 1.2, 0)
            mag, _ = cv2.cartToPolar(flow[..., 0], flow[..., 1])
            flow_mags.append(float(np.mean(mag)))
            radial_proj = flow[..., 0] * ux + flow[..., 1] * uy
            divergences.append(float(np.mean(radial_proj)))
        prev_gray = gray

    mean_mag = float(np.mean(flow_mags))
    mean_div = float(np.mean(divergences))
    mag_jitter = float(np.std(flow_mags)) if len(flow_mags) > 1 else 0.0

    # Segmentasi semantik deterministik tingkat piksel (zona gerak Farneback vs person/skin)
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

    # Estimasi intent & emotion sebagai sinyal bantu non-deterministik.
    if mean_div > 0.35 and mean_mag > 1.2:
        intent_label = "approaching_hazard"
    elif mean_div < -0.35 and mean_mag > 1.0:
        intent_label = "retreating"
    else:
        intent_label = "stationary"

    stress_score = min(1.0, (mean_mag * 0.12) + (mag_jitter * 0.25))
    if stress_score >= 0.85:
        emotion_label = "panicked"
    elif stress_score >= 0.70:
        emotion_label = "stressed"
    else:
        emotion_label = "calm"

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


def dispatch(req: dict) -> dict:
    cmd = req.get("command")
    if cmd == "ping":
        return {"ok": True, "opencv": cv2.__version__, "numpy": np.__version__}
    if cmd == "extract_face_embedding":
        return handle_extract_face_embedding(req)
    if cmd == "verify_face_liveness":
        return handle_verify_face_liveness(req)
    if cmd == "analyze_multisensor_frames":
        return handle_analyze_multisensor_frames(req)
    return {"ok": False, "error": f"Perintah worker tidak dikenal: {cmd}"}


def main() -> int:
    if (FACE_CASCADE is not None and FACE_CASCADE.empty()) or (EYE_CASCADE is not None and EYE_CASCADE.empty()):
        sys.stderr.write("Kesalahan: gagal memuat classifier Haar OpenCV.\n")
        return 1

    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        req_id = None
        try:
            req = json.loads(line)
            req_id = req.get("requestId")
            res = dispatch(req)
        except Exception as err:
            res = {"ok": False, "error": f"Kesalahan worker Python: {err}"}

        if req_id is not None:
            res["requestId"] = req_id
        sys.stdout.write(json.dumps(res, ensure_ascii=False) + "\n")
        sys.stdout.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
