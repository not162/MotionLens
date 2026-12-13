#!/usr/bin/env python3
"""
Modul Pre-Processing Deteksi Gambar & Ekstraksi Label Segmentasi Berbasis YOLO Ultralytics.
Fungsi utama:
  1. Adaptive Gamma + CLAHE (LAB) + Bilateral Denoise untuk pencahayaan minim/kontras rendah.
  2. Ultralytics LetterBox Resize (640x640, stride=32, pad=114) siap tensor RGB FP32 [0..1].
  3. Deteksi & Auto-Labelling Segmentasi format Ultralytics YOLO (.txt poligon ternormalisasi),
     mendukung model .pt Ultralytics opsional maupun ekstraksi kontur adaptif deterministik.
"""

import base64
import inspect
import json
import sys
from pathlib import Path

import cv2
import numpy as np

try:
    import ultralytics
    from ultralytics.data.augment import LetterBox

    ULTRALYTICS_VERSION = getattr(ultralytics, "__version__", "available")
    HAS_ULTRALYTICS = True
except Exception:
    ULTRALYTICS_VERSION = None
    LetterBox = None
    HAS_ULTRALYTICS = False


SEG_CLASS_MAP = {
    "background": 0,
    "person": 1,
    "hand": 2,
    "fruit": 3,
    "living_other": 4,
    "object_non_living": 5,
    "motion_active": 6,
}


def decode_image_b64(raw_b64: str) -> np.ndarray:
    payload = raw_b64.split(",", 1)[1] if "," in raw_b64 else raw_b64
    raw_bytes = base64.b64decode(payload)
    arr = np.frombuffer(raw_bytes, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Gagal mendekode gambar base64.")
    return img


def letterbox_ultralytics(image: np.ndarray, new_shape=(640, 640), stride: int = 32):
    """Menerapkan Ultralytics LetterBox resmi bila tersedia, dengan fallback OpenCV identik."""
    h0, w0 = image.shape[:2]
    scale = min(new_shape[0] / float(h0), new_shape[1] / float(w0))
    new_unpad = (int(round(w0 * scale)), int(round(h0 * scale)))
    dw = (new_shape[1] - new_unpad[0]) / 2.0
    dh = (new_shape[0] - new_unpad[1]) / 2.0

    if LetterBox is not None:
        lb_params = inspect.signature(LetterBox.__init__).parameters
        scale_kw = "scale_fill" if "scale_fill" in lb_params else "scaleFill"
        lb_kwargs = {
            "new_shape": new_shape,
            "auto": False,
            scale_kw: False,
            "scaleup": True,
            "stride": stride,
        }
        lb = LetterBox(**lb_kwargs)
        lb_img = lb(image=image)
    else:
        resized = cv2.resize(image, new_unpad, interpolation=cv2.INTER_LINEAR)
        top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
        left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
        lb_img = cv2.copyMakeBorder(
            resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114)
        )

    return lb_img, {
        "targetSize": [int(new_shape[1]), int(new_shape[0])],
        "origSize": [int(w0), int(h0)],
        "scale": round(float(scale), 5),
        "padX": round(float(dw), 2),
        "padY": round(float(dh), 2),
        "stride": int(stride),
        "ultralyticsLetterBoxUsed": bool(LetterBox is not None),
    }


def preprocess_image_for_yolo(
    image_bgr: np.ndarray,
    target_size: int = 640,
    clahe_clip: float = 2.0,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Menjalankan adaptive gamma + LAB CLAHE + bilateral denoise + LetterBox Ultralytics."""
    if image_bgr is None or image_bgr.size == 0:
        raise ValueError("Input gambar kosong.")

    lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    luma_before = float(np.mean(l_ch))
    contrast_before = float(np.std(l_ch))
    sharp_before = float(cv2.Laplacian(l_ch, cv2.CV_64F).var())

    # Koreksi gamma adaptif berdasarkan kecerahan awal
    if luma_before < 85.0:
        gamma = 0.72
    elif luma_before > 185.0:
        gamma = 1.25
    else:
        gamma = 1.0

    if abs(gamma - 1.0) > 1e-3:
        lut = np.array(
            [np.clip(((i / 255.0) ** gamma) * 255.0, 0, 255) for i in range(256)],
            dtype=np.uint8,
        )
        l_corr = cv2.LUT(l_ch, lut)
    else:
        l_corr = l_ch

    # CLAHE adaptif pada channel L (melindungi warna asli objek/kulit/buah)
    clahe = cv2.createCLAHE(clipLimit=float(clahe_clip), tileGridSize=(8, 8))
    l_eq = clahe.apply(l_corr)
    enhanced_bgr = cv2.cvtColor(cv2.merge((l_eq, a_ch, b_ch)), cv2.COLOR_LAB2BGR)
    denoised_bgr = cv2.bilateralFilter(enhanced_bgr, d=5, sigmaColor=28, sigmaSpace=28)

    luma_after = float(np.mean(l_eq))
    contrast_after = float(np.std(l_eq))
    sharp_after = float(cv2.Laplacian(l_eq, cv2.CV_64F).var())

    lb_img, lb_meta = letterbox_ultralytics(denoised_bgr, new_shape=(target_size, target_size), stride=32)
    # Normalisasi tensor RGB [0..1] siap model Ultralytics
    rgb_tensor = cv2.cvtColor(lb_img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    tensor_chw = np.transpose(rgb_tensor, (2, 0, 1))

    contrast_gain = round(contrast_after / max(1.0, contrast_before), 4)
    sharp_ratio = round(sharp_after / max(1.0, sharp_before), 4)
    quality_score = round(
        min(
            100.0,
            max(
                0.0,
                42.0 * min(1.5, contrast_gain)
                + 28.0 * min(1.5, max(0.7, sharp_ratio))
                + 30.0 * (1.0 - abs(luma_after - 128.0) / 128.0),
            ),
        ),
        2,
    )

    metrics = {
        "ultralyticsInstalled": HAS_ULTRALYTICS,
        "ultralyticsVersion": ULTRALYTICS_VERSION,
        "gammaApplied": gamma,
        "claheClipLimit": float(clahe_clip),
        "lumaBefore": round(luma_before, 2),
        "lumaAfter": round(luma_after, 2),
        "contrastBefore": round(contrast_before, 2),
        "contrastAfter": round(contrast_after, 2),
        "contrastGain": contrast_gain,
        "sharpnessRatio": sharp_ratio,
        "tensorShape": [1, int(tensor_chw.shape[0]), int(tensor_chw.shape[1]), int(tensor_chw.shape[2])],
        "tensorMin": round(float(np.min(tensor_chw)), 4),
        "tensorMax": round(float(np.max(tensor_chw)), 4),
        "preprocQualityScore": quality_score,
        "letterbox": lb_meta,
    }
    return lb_img, denoised_bgr, metrics


def extract_segmentation_polygons(
    denoised_bgr: np.ndarray,
    model_path: str | None = None,
    conf_threshold: float = 0.25,
) -> dict:
    """
    Mengekstrak poligon segmentasi ternormalisasi dalam format Ultralytics YOLO Seg (.txt).
    Menggunakan model Ultralytics .pt bila tersedia/diminta, dan kontur adaptif deterministik
    untuk menjamin proses train-labelling segmentasi tetap berjalan offline/tanpa bobot eksternal.
    """
    h, w = denoised_bgr.shape[:2]
    annotations = []
    yolo_txt_lines = []
    inference_backend = "opencv_adaptive_contour_labeller"

    if model_path and HAS_ULTRALYTICS and Path(model_path).is_file():
        try:
            model = ultralytics.YOLO(model_path)
            results = model.predict(source=denoised_bgr, conf=conf_threshold, verbose=False)
            inference_backend = f"ultralytics_yolo:{Path(model_path).name}"
            for res in results:
                names = getattr(res, "names", {}) or {}
                if getattr(res, "masks", None) is not None and res.masks.xyn is not None:
                    cls_list = res.boxes.cls.tolist() if res.boxes is not None else []
                    conf_list = res.boxes.conf.tolist() if res.boxes is not None else []
                    for idx, poly in enumerate(res.masks.xyn):
                        if len(poly) < 3:
                            continue
                        raw_cls_id = int(cls_list[idx]) if idx < len(cls_list) else 5
                        raw_name = str(names.get(raw_cls_id, "object_non_living")).lower()
                        mapped_id = SEG_CLASS_MAP.get(raw_name, 1 if raw_name == "person" else 5)
                        coords = [round(float(val), 5) for pt in poly[:24] for val in pt]
                        conf = round(float(conf_list[idx]), 4) if idx < len(conf_list) else 0.75
                        annotations.append(
                            {
                                "classId": mapped_id,
                                "className": raw_name,
                                "confidence": conf,
                                "polygonNorm": coords,
                                "source": "ultralytics_mask",
                            }
                        )
                        yolo_txt_lines.append(f"{mapped_id} " + " ".join(str(c) for c in coords))
        except Exception:
            annotations = []

    # Auto-labeller kontur deterministik dari peta gradien/saliensi pra-pemrosesan
    if not annotations:
        gray = cv2.cvtColor(denoised_bgr, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        edges = cv2.Canny(blurred, 40, 120)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
        closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)
        contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        min_area = max(16.0, float(h * w) * 0.004)
        for cnt in sorted(contours, key=cv2.contourArea, reverse=True)[:8]:
            area = float(cv2.contourArea(cnt))
            if area < min_area:
                continue
            eps = 0.02 * cv2.arcLength(cnt, True)
            approx = cv2.approxPolyDP(cnt, eps, True)
            if len(approx) < 3:
                x, y, bw, bh = cv2.boundingRect(cnt)
                pts = [(x, y), (x + bw, y), (x + bw, y + bh), (x, y + bh)]
            else:
                pts = [(int(p[0][0]), int(p[0][1])) for p in approx[:16]]
            coords = []
            for px, py in pts:
                coords.append(round(max(0.0, min(1.0, px / float(max(1, w)))), 5))
                coords.append(round(max(0.0, min(1.0, py / float(max(1, h)))), 5))
            area_ratio = area / float(max(1, h * w))
            cls_id = SEG_CLASS_MAP["person"] if area_ratio > 0.14 else SEG_CLASS_MAP["object_non_living"]
            cls_name = "person" if cls_id == 1 else "object_non_living"
            conf = round(min(0.95, 0.52 + area_ratio * 1.4), 4)
            annotations.append(
                {
                    "classId": cls_id,
                    "className": cls_name,
                    "confidence": conf,
                    "polygonNorm": coords,
                    "areaRatio": round(area_ratio, 4),
                    "source": "preproc_contour_auto_label",
                }
            )
            yolo_txt_lines.append(f"{cls_id} " + " ".join(str(c) for c in coords))

    return {
        "inferenceBackend": inference_backend,
        "annotationCount": len(annotations),
        "annotations": annotations,
        "yoloSegTxt": "\n".join(yolo_txt_lines),
    }


def make_synthetic_validation_image(width: int = 320, height: int = 240) -> np.ndarray:
    img = np.full((height, width, 3), 24, dtype=np.uint8)
    cv2.rectangle(img, (40, 50), (140, 210), (70, 175, 95), -1)
    cv2.circle(img, (235, 130), 42, (40, 145, 235), -1)
    return img


def run_yolo_preproc_pipeline(req: dict) -> dict:
    target_size = int(req.get("targetSize") or 640)
    clahe_clip = float(req.get("claheClipLimit") or 2.0)
    model_path = req.get("modelPath")

    if isinstance(req.get("imageB64"), str) and req["imageB64"].strip():
        img = decode_image_b64(req["imageB64"])
    elif isinstance(req.get("imagePath"), str) and Path(req["imagePath"]).is_file():
        img = cv2.imread(req["imagePath"], cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError(f"Gagal membaca gambar: {req['imagePath']}")
    else:
        img = make_synthetic_validation_image()

    _, denoised_bgr, metrics = preprocess_image_for_yolo(img, target_size=target_size, clahe_clip=clahe_clip)
    seg_labels = extract_segmentation_polygons(denoised_bgr, model_path=model_path)

    return {
        "engine": "ultralytics-yolo-preproc-v1",
        "preproc": metrics,
        "segmentationLabels": seg_labels,
        "bridgePacket": {
            "mode": "yolo_preproc_to_seg_train",
            "preprocQualityScore": metrics["preprocQualityScore"],
            "annotationCount": seg_labels["annotationCount"],
            "contrastGain": metrics["contrastGain"],
        },
    }


def main() -> int:
    raw_args = sys.argv[1:]
    if "--stdin-json" in raw_args or "-" in raw_args:
        raw = sys.stdin.read().strip()
        req = json.loads(raw) if raw else {}
        print(json.dumps(run_yolo_preproc_pipeline(req), ensure_ascii=False))
        return 0

    if len(raw_args) >= 2 and raw_args[0] == "--image":
        out = run_yolo_preproc_pipeline({"imagePath": raw_args[1]})
        print(json.dumps(out, ensure_ascii=False))
        return 0

    print(json.dumps(run_yolo_preproc_pipeline({}), ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
