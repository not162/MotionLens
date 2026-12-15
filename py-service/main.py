"""
Layanan Python FastAPI MotionLens (`py-service`) untuk KV Cache Suite (Ada-KV, DMS 8x, EchoKV,
Sim-LLM Edge LSH, KVLink), kalibrasi Humanoid Behavior Cloning, & orkestrasi ke Rust/Go via Vercel Service Bindings.
"""

import json
import os
import sys
import urllib.error
import urllib.request
from typing import Any, Dict, Optional

import numpy as np
from fastapi import FastAPI, Request

# Pastikan root / modul lokal terimpor dengan aman
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
if CURRENT_DIR not in sys.path:
    sys.path.insert(0, CURRENT_DIR)

from kv_cache_suite import (  # noqa: E402
    ada_kv_adaptive_budget,
    dms_dynamic_sparsification,
    echokv_similarity_compress,
    kvlink_stitch_segments,
    run_full_kv_cache_suite,
    sim_llm_edge_reuse,
)
from voice_9stage_entropy import (  # noqa: E402
    analyze_intonation_and_topic_python,
    evaluate_suwiki_csv_math_python,
    run_gemma4_architecture_python,
    run_ntp_mtp_rl_continuous_batch_python,
    run_voice_9stage_python,
    search_public_slr_datasets_python,
)
from finetune_2core_8gb import run_2core_8gb_finetuning_suite  # noqa: E402

app = FastAPI(title="MotionLens Python CV & KV-Cache Service")


def call_bound_service(env_var: str, path: str, payload: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    base_url = os.environ.get(env_var, "").strip()
    if not base_url:
        return {"called": False, "reason": f"Binding {env_var} tidak tersedia (mode lokal/independen)."}
    target_url = base_url.rstrip("/") + path
    body_bytes = json.dumps(payload or {}).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(
        target_url,
        data=body_bytes,
        method="POST" if payload is not None else "GET",
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=8) as resp:
            return {"called": True, "status": resp.status, "data": json.loads(resp.read().decode("utf-8"))}
    except Exception as err:
        return {"called": True, "error": str(err)}


@app.get("/api/py/health")
def py_health():
    return {
        "ok": True,
        "runtime": "python-fastapi",
        "pythonVersion": sys.version.split()[0],
        "numpyVersion": np.__version__,
        "bindingsConfigured": {
            "rustCore": bool(os.environ.get("RUST_CORE_INTERNAL_URL")),
            "goApi": bool(os.environ.get("GO_AI_INTERNAL_URL")),
        },
        "kvAlgorithms": ["Ada-KV", "DMS", "EchoKV", "Sim-LLM", "KVLink"],
    }


@app.get("/api/py/kv-benchmark")
@app.post("/api/py/kv-benchmark")
def py_kv_benchmark():
    suite = run_full_kv_cache_suite({})
    rust_sync = call_bound_service("RUST_CORE_INTERNAL_URL", "/api/rust/kv", {"mode": "kv_suite"})
    return {
        "pythonSuite": suite,
        "rustBindingSync": rust_sync,
    }


@app.get("/api/py/kv-optimize")
def py_kv_optimize_get(budget: int = 256):
    return run_full_kv_cache_suite({"totalBudget": budget})


@app.post("/api/py/kv-optimize")
async def py_kv_optimize(request: Request):
    body = await request.json() if (await request.body()) else {}
    return run_full_kv_cache_suite(body)


@app.get("/api/py/humanoid-targets")
def py_humanoid_targets_get(hazardState: str = "SAFE", handSpeedNormSec: float = 0.1, voiceDistress: float = 0.0, faceNoseX: float = 0.5):
    hazard_state = str(hazardState).upper()
    hand_speed = max(0.0, float(handSpeedNormSec))
    distress = max(0.0, min(1.0, float(voiceDistress)))
    nose_x = max(0.0, min(1.0, float(faceNoseX)))
    arm_speed = 0.0 if hazard_state == "E_STOP" else max(0.2, min(1.0, 0.88 - hand_speed * 0.65 - distress * 0.35))
    gripper_comp = min(1.0, max(0.15, 0.68 + distress * 0.28 + (0.12 if hazard_state == "E_STOP" else 0.0)))
    head_yaw = max(-1.0, min(1.0, (nose_x - 0.5) * 2.0))
    return {
        "runtime": "python-fastapi",
        "targetArmSpeedScale": round(arm_speed, 4),
        "targetGripperCompliance": round(gripper_comp, 4),
        "targetHeadYawNorm": round(head_yaw, 4),
        "kvAllocation": ada_kv_adaptive_budget(),
    }


@app.post("/api/py/humanoid-targets")
async def py_humanoid_targets(request: Request):
    body = await request.json() if (await request.body()) else {}
    return py_humanoid_targets_get(
        hazardState=body.get("hazardState", "SAFE"),
        handSpeedNormSec=float(body.get("handSpeedNormSec", 0.1)),
        voiceDistress=float(body.get("voiceDistress", 0.0)),
        faceNoseX=float(body.get("faceNoseX", 0.5)),
    )


@app.get("/api/py/suwiki-metrics")
def py_suwiki_metrics_get(nlls: str = ""):
    parsed = [float(x) for x in nlls.split(",") if x.strip()] if nlls.strip() else None
    return evaluate_suwiki_csv_math_python(parsed)


@app.post("/api/py/suwiki-metrics")
async def py_suwiki_metrics_post(request: Request):
    body = await request.json() if (await request.body()) else {}
    nlls = body.get("nlls") if isinstance(body.get("nlls"), list) else None
    return evaluate_suwiki_csv_math_python(nlls)


@app.get("/api/py/voice-studio")
def py_voice_studio_get(q: str = "", dataset: str = "ALL", text: str = ""):
    return {
        "slrSearch": search_public_slr_datasets_python(query=q, dataset=dataset),
        "nineStagePipeline": run_voice_9stage_python({"query": q, "dataset": dataset, "transcript": text}),
    }


@app.post("/api/py/voice-studio")
async def py_voice_studio_post(request: Request):
    body = await request.json() if (await request.body()) else {}
    res = run_voice_9stage_python(body)
    rust_sync = call_bound_service("RUST_CORE_INTERNAL_URL", "/api/rust/voice-entropy", body)
    return {
        **res,
        "rustBindingSync": rust_sync,
    }


@app.get("/api/py/voice-intonation")
def py_voice_intonation_get(transcript: str = "", f0MeanHz: float = 165.0, f0StdHz: float = 22.0, centroidHz: float = 1750.0):
    payload = {"transcript": transcript, "f0MeanHz": f0MeanHz, "f0StdHz": f0StdHz, "centroidHz": centroidHz}
    res = analyze_intonation_and_topic_python(payload)
    rust_sync = call_bound_service("RUST_CORE_INTERNAL_URL", "/api/rust/voice-intonation", payload)
    go_sync = call_bound_service("GO_AI_INTERNAL_URL", "/api/go/voice-intonation", payload)
    return {
        **res,
        "rustBindingSync": rust_sync,
        "goBindingSync": go_sync,
    }


@app.post("/api/py/voice-intonation")
async def py_voice_intonation_post(request: Request):
    body = await request.json() if (await request.body()) else {}
    res = analyze_intonation_and_topic_python(body)
    rust_sync = call_bound_service("RUST_CORE_INTERNAL_URL", "/api/rust/voice-intonation", body)
    go_sync = call_bound_service("GO_AI_INTERNAL_URL", "/api/go/voice-intonation", body)
    return {
        **res,
        "rustBindingSync": rust_sync,
        "goBindingSync": go_sync,
    }


@app.get("/api/py/ntp-mtp-batch")
def py_ntp_mtp_batch_get(concurrentUsers: int = 32, transcript: str = "", clarityScore: float = 82.0):
    payload = {"concurrentUsers": concurrentUsers, "transcript": transcript, "clarityScore": clarityScore}
    res = run_ntp_mtp_rl_continuous_batch_python(payload)
    kv_res = run_full_kv_cache_suite({"taskSummary": f"py-batch:{concurrentUsers}", "totalBudget": min(2048, concurrentUsers * 24)})
    rust_sync = call_bound_service("RUST_CORE_INTERNAL_URL", "/api/rust/ntp-mtp-batch", payload)
    go_sync = call_bound_service("GO_AI_INTERNAL_URL", "/api/go/continuous-batch", payload)
    return {
        **res,
        "kvCacheBridge": {
            "adaKv": kv_res.get("adaKv", {}).get("lossBoundReductionPct"),
            "dms": kv_res.get("dms", {}).get("achievedCompressionRatio"),
            "simLlmReuse": kv_res.get("simLlmReuse", {}).get("cacheHit"),
        },
        "rustBindingSync": rust_sync,
        "goBindingSync": go_sync,
    }


@app.get("/api/py/finetune-2core")
def py_finetune_2core_get(mode: str = "both", epochs: int = 14, batchSize: int = 4, imgsz: int = 320, requestedFullModelParamsM: float = 0.0):
    payload = {
        "mode": mode,
        "epochs": epochs,
        "batchSize": batchSize,
        "imgsz": imgsz,
        "requestedFullModelParamsM": requestedFullModelParamsM,
    }
    res = run_2core_8gb_finetuning_suite(payload)
    rust_sync = call_bound_service("RUST_CORE_INTERNAL_URL", "/api/rust/finetune-2core", payload)
    go_sync = call_bound_service("GO_AI_INTERNAL_URL", "/api/go/finetune-2core", payload)
    return {**res, "rustBindingSync": rust_sync, "goBindingSync": go_sync}


@app.post("/api/py/finetune-2core")
async def py_finetune_2core_post(request: Request):
    body = await request.json() if (await request.body()) else {}
    res = run_2core_8gb_finetuning_suite(body)
    rust_sync = call_bound_service("RUST_CORE_INTERNAL_URL", "/api/rust/finetune-2core", body)
    go_sync = call_bound_service("GO_AI_INTERNAL_URL", "/api/go/finetune-2core", body)
    return {**res, "rustBindingSync": rust_sync, "goBindingSync": go_sync}


@app.get("/api/py/gemma4")
def py_gemma4_get(numLayers: int = 10, localPerGlobal: int = 4, transcript: str = ""):
    payload = {"numLayers": numLayers, "localPerGlobal": localPerGlobal, "transcript": transcript}
    res = run_gemma4_architecture_python(payload)
    rust_sync = call_bound_service("RUST_CORE_INTERNAL_URL", "/api/rust/gemma4", payload)
    go_sync = call_bound_service("GO_AI_INTERNAL_URL", "/api/go/gemma4", payload)
    return {**res, "rustBindingSync": rust_sync, "goBindingSync": go_sync}


@app.post("/api/py/gemma4")
async def py_gemma4_post(request: Request):
    body = await request.json() if (await request.body()) else {}
    res = run_gemma4_architecture_python(body)
    rust_sync = call_bound_service("RUST_CORE_INTERNAL_URL", "/api/rust/gemma4", body)
    go_sync = call_bound_service("GO_AI_INTERNAL_URL", "/api/go/gemma4", body)
    return {**res, "rustBindingSync": rust_sync, "goBindingSync": go_sync}


@app.post("/api/py/ntp-mtp-batch")
async def py_ntp_mtp_batch_post(request: Request):
    body = await request.json() if (await request.body()) else {}
    res = run_ntp_mtp_rl_continuous_batch_python(body)
    kv_res = run_full_kv_cache_suite({"taskSummary": f"py-batch:{res['concurrentUsers']}", "totalBudget": min(2048, res["concurrentUsers"] * 24)})
    rust_sync = call_bound_service("RUST_CORE_INTERNAL_URL", "/api/rust/ntp-mtp-batch", body)
    go_sync = call_bound_service("GO_AI_INTERNAL_URL", "/api/go/continuous-batch", body)
    return {
        **res,
        "kvCacheBridge": {
            "adaKv": kv_res.get("adaKv", {}).get("lossBoundReductionPct"),
            "dms": kv_res.get("dms", {}).get("achievedCompressionRatio"),
            "simLlmReuse": kv_res.get("simLlmReuse", {}).get("cacheHit"),
        },
        "rustBindingSync": rust_sync,
        "goBindingSync": go_sync,
    }


@app.get("/api/py/finetune-2core")
def py_finetune_2core_get(mode: str = "both", epochs: int = 14, batchSize: int = 4, imgsz: int = 320, requestedFullModelParamsM: float = 0.0):
    payload = {
        "mode": mode,
        "epochs": epochs,
        "batchSize": batchSize,
        "imgsz": imgsz,
        "requestedFullModelParamsM": requestedFullModelParamsM,
    }
    res = run_2core_8gb_finetuning_suite(payload)
    rust_sync = call_bound_service("RUST_CORE_INTERNAL_URL", "/api/rust/finetune-2core", payload)
    go_sync = call_bound_service("GO_AI_INTERNAL_URL", "/api/go/finetune-2core", payload)
    return {**res, "rustBindingSync": rust_sync, "goBindingSync": go_sync}


@app.post("/api/py/finetune-2core")
async def py_finetune_2core_post(request: Request):
    body = await request.json() if (await request.body()) else {}
    res = run_2core_8gb_finetuning_suite(body)
    rust_sync = call_bound_service("RUST_CORE_INTERNAL_URL", "/api/rust/finetune-2core", body)
    go_sync = call_bound_service("GO_AI_INTERNAL_URL", "/api/go/finetune-2core", body)
    return {**res, "rustBindingSync": rust_sync, "goBindingSync": go_sync}
