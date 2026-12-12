#!/usr/bin/env python3
"""Modul analisis optical flow (Farneback) offline untuk file video MotionLens."""

import json
import sys
from pathlib import Path

import cv2
import numpy as np

TARGET_WIDTH = 320
TARGET_HEIGHT = 240


def analyze_video(video_path: Path) -> dict:
    """Membaca video frame demi frame dan menghitung metrik aktivitas serta kehalusan."""
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"Gagal membuka file video: {video_path}")

    fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
    prev_gray = None
    frame_count = 0
    flow_magnitudes = []

    try:
        while True:
            success, frame = capture.read()
            if not success:
                break

            frame_count += 1
            resized_frame = cv2.resize(
                frame,
                (TARGET_WIDTH, TARGET_HEIGHT),
                interpolation=cv2.INTER_AREA,
            )
            gray_frame = cv2.cvtColor(resized_frame, cv2.COLOR_BGR2GRAY)

            if prev_gray is not None:
                # Menghitung optical flow padat metode Farneback antar dua frame berurutan.
                flow = cv2.calcOpticalFlowFarneback(
                    prev_gray,
                    gray_frame,
                    None,
                    pyr_scale=0.5,
                    levels=3,
                    winsize=15,
                    iterations=3,
                    poly_n=5,
                    poly_sigma=1.2,
                    flags=0,
                )
                magnitude, _ = cv2.cartToPolar(flow[..., 0], flow[..., 1])
                flow_magnitudes.append(float(np.mean(magnitude)))

            prev_gray = gray_frame
    finally:
        capture.release()

    # Menangani video yang memiliki kurang dari dua frame agar tetap menghasilkan JSON valid.
    if not flow_magnitudes:
        mean_magnitude = 0.0
        mean_diff = 0.0
    else:
        magnitudes_array = np.asarray(flow_magnitudes, dtype=np.float64)
        mean_magnitude = float(np.mean(magnitudes_array))
        if len(magnitudes_array) > 1:
            mean_diff = float(np.mean(np.abs(np.diff(magnitudes_array))))
        else:
            mean_diff = 0.0

    activity = min(100.0, mean_magnitude * 20.0)
    smoothness = max(0.0, 100.0 - mean_diff * 50.0)

    result = {
        "activity": round(activity, 2),
        "smoothness": round(smoothness, 2),
        "frames": frame_count,
        "mean_flow_magnitude": round(mean_magnitude, 4),
    }
    if fps > 0.0:
        result["fps"] = round(fps, 2)
        result["duration_seconds"] = round(frame_count / fps, 2)

    return result


def main() -> int:
    """Titik masuk CLI: membaca path video dari argumen dan mencetak JSON ke stdout."""
    if len(sys.argv) < 2 or sys.argv[1] in ("-h", "--help"):
        print(
            "Penggunaan: python analyzer.py <path_video> > metrics.json",
            file=sys.stderr,
        )
        return 0 if len(sys.argv) >= 2 else 1

    video_path = Path(sys.argv[1])
    if not video_path.is_file():
        print(
            f"Kesalahan: file video tidak ditemukan: {video_path}",
            file=sys.stderr,
        )
        return 1

    try:
        metrics = analyze_video(video_path)
    except Exception as error:
        print(f"Kesalahan analisis video: {error}", file=sys.stderr)
        return 1

    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
