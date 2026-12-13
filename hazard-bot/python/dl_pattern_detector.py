#!/usr/bin/env python3
"""Salinan sinkron modul PyTorch Deep Learning + Pattern Recognition Deteksi Objek untuk HazardBot."""
from pathlib import Path
import importlib.util
import json
import sys

ROOT_DL = Path(__file__).resolve().parents[2] / "python" / "dl_pattern_detector.py"
if ROOT_DL.is_file():
    spec = importlib.util.spec_from_file_location("motionlens_dl_pattern", str(ROOT_DL))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    run_deep_pattern_pipeline = mod.run_deep_pattern_pipeline
else:
    def run_deep_pattern_pipeline(req: dict) -> dict:
        dets = req.get("detections") or []
        return {
            "engine": "pytorch-pattern-fallback",
            "pytorchInstalled": False,
            "keptDetections": len(dets),
            "detections": dets,
        }


if __name__ == "__main__":
    raw = sys.stdin.read().strip() if "--stdin-json" in sys.argv[1:] else "{}"
    print(json.dumps(run_deep_pattern_pipeline(json.loads(raw or "{}")), ensure_ascii=False))
