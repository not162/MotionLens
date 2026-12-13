"""
Mesin Evaluasi Keselamatan Multisensor & Fusi Suara + Tangan + Wajah (Python Primary Engine untuk HazardBot).
Mengacu pada standar ISO/TS 15066 (kolaborasi robot-manusia) dan IEC 61508 (fail-closed).
"""

from __future__ import annotations

import time
from typing import Any, Dict, List

from voice_qc import screen_voice_python

DEFAULT_SAFETY_THRESHOLDS = {
    "maxSensorAgeMs": 1500,
    "estopDistanceMeters": 0.8,
    "cautionDistanceMeters": 2.0,
    "estopCollisionRisk": 0.85,
    "cautionCollisionRisk": 0.45,
    "maxSafeGasPpm": 50.0,
    "maxSafeTempC": 65.0,
    "cautionStressScore": 0.70,
}


def evaluate_multisensor_safety_python(
    telemetry: Dict[str, Any],
    locale: str = "id",
    now_ms: int | None = None,
) -> Dict[str, Any]:
    now = int(now_ms if now_ms is not None else time.time() * 1000)
    t = telemetry or {}
    triggers: List[Dict[str, str]] = []
    state = "SAFE"
    max_speed = 1.0

    sensor_online = t.get("sensorOnline", True) is True
    ts_ms = int(t.get("timestampMs") or 0)
    age_ms = abs(now - ts_ms) if ts_ms else 999999

    if (not sensor_online) or (age_ms > DEFAULT_SAFETY_THRESHOLDS["maxSensorAgeMs"]):
        state = "E_STOP"
        max_speed = 0.0
        triggers.append(
            {
                "code": "SENSOR_HEARTBEAT_STALE",
                "severity": "CRITICAL",
                "message": (
                    "Heartbeat sensor kedaluwarsa/offline; robot masuk E-STOP (fail-closed)."
                    if locale == "id"
                    else "Sensor heartbeat stale/offline; entering fail-closed E-STOP."
                ),
            }
        )

    collision = t.get("collision") or {}
    distance = float(collision.get("distanceMeters", 99.0))
    risk = float(collision.get("risk", 0.0))
    if distance <= DEFAULT_SAFETY_THRESHOLDS["estopDistanceMeters"] or risk >= DEFAULT_SAFETY_THRESHOLDS["estopCollisionRisk"]:
        state = "E_STOP"
        max_speed = 0.0
        triggers.append(
            {
                "code": "COLLISION_IMMINENT",
                "severity": "CRITICAL",
                "message": (
                    f"Jarak halangan {distance:.2f}m terlalu dekat; E-STOP aktif."
                    if locale == "id"
                    else f"Obstacle distance {distance:.2f}m below E-STOP threshold."
                ),
            }
        )
    elif distance <= DEFAULT_SAFETY_THRESHOLDS["cautionDistanceMeters"] or risk >= DEFAULT_SAFETY_THRESHOLDS["cautionCollisionRisk"]:
        if state == "SAFE":
            state = "CAUTION_SLOWDOWN"
        max_speed = min(max_speed, 0.35)
        triggers.append(
            {
                "code": "COLLISION_CAUTION",
                "severity": "HIGH",
                "message": (
                    f"Objek memasuki zona hati-hati ({distance:.2f}m); kecepatan dibatasi 35%."
                    if locale == "id"
                    else f"Obstacle in caution zone ({distance:.2f}m); speed capped at 35%."
                ),
            }
        )

    env = t.get("environment") or {}
    gas_ppm = float(env.get("gasPpm", 0.0))
    temp_c = float(env.get("temperatureC", 25.0))
    if gas_ppm >= DEFAULT_SAFETY_THRESHOLDS["maxSafeGasPpm"] or temp_c >= DEFAULT_SAFETY_THRESHOLDS["maxSafeTempC"]:
        state = "E_STOP"
        max_speed = 0.0
        triggers.append(
            {
                "code": "HAZARDOUS_ENVIRONMENT",
                "severity": "CRITICAL",
                "message": (
                    f"Gas berbahaya ({gas_ppm} ppm) atau suhu tinggi ({temp_c} C) terdeteksi; E-STOP."
                    if locale == "id"
                    else f"Hazardous gas ({gas_ppm} ppm) or high temp ({temp_c} C); E-STOP active."
                ),
            }
        )

    emotion = t.get("emotion") or {}
    stress_score = float(emotion.get("stressScore", 0.0)) if isinstance(emotion, dict) else 0.0
    if stress_score >= DEFAULT_SAFETY_THRESHOLDS["cautionStressScore"]:
        if state == "SAFE":
            state = "CAUTION_SLOWDOWN"
        max_speed = min(max_speed, 0.35)
        triggers.append(
            {
                "code": "OPERATOR_DISTRESS_EMOTION",
                "severity": "MEDIUM",
                "message": (
                    f"Terdeteksi stres operator ({stress_score:.2f}); mode pelan aktif."
                    if locale == "id"
                    else f"Operator distress detected ({stress_score:.2f}); caution speed enabled."
                ),
            }
        )

    voice_in = t.get("voice")
    voice_qc = (
        voice_in
        if isinstance(voice_in, dict) and voice_in.get("qcWorkerEngine")
        else (
            screen_voice_python(
                transcript=voice_in.get("transcript", ""),
                acoustic=voice_in.get("acoustic"),
                hint_locale=voice_in.get("hintLocale", locale),
                strict_en_id_only=bool(voice_in.get("strictEnIdOnly", False)),
            )
            if isinstance(voice_in, dict)
            else None
        )
    )

    hand = t.get("handMetrics") or {}
    hand_speed = max(0.0, float(hand.get("speedNormSec", t.get("handSpeedNormSec", 0.0))))
    face = t.get("faceMetrics") or {}
    face_stress = 0.45 if float(face.get("mar", 0.05)) >= 0.2 else max(0.1, stress_score)
    voice_distress = float(voice_qc.get("distressScore", 0.0)) if voice_qc else 0.0
    fused_score = round(0.50 * voice_distress + 0.28 * min(1.0, hand_speed * 1.4) + 0.22 * face_stress, 4)

    if voice_qc:
        if voice_qc.get("normalizedIntent") in ("EMERGENCY_STOP", "DISTRESS_HELP"):
            state = "E_STOP"
            max_speed = 0.0
            triggers.append(
                {
                    "code": "VOICE_EMERGENCY_STOP",
                    "severity": "CRITICAL",
                    "message": (
                        f"Perintah suara darurat ({voice_qc['detectedLanguage']}/{voice_qc['detectedDialect']}): {voice_qc['canonicalCommandId']}."
                        if locale == "id"
                        else f"Emergency voice command ({voice_qc['detectedLanguage']}/{voice_qc['detectedDialect']}): {voice_qc['canonicalCommandEn']}."
                    ),
                }
            )
        elif voice_qc.get("normalizedIntent") == "CAUTION_SLOW" or fused_score >= 0.56:
            if state == "SAFE":
                state = "CAUTION_SLOWDOWN"
            max_speed = min(max_speed, 0.35)
            triggers.append(
                {
                    "code": "MULTIMODAL_VOICE_CAUTION",
                    "severity": "HIGH",
                    "message": (
                        f"Risiko fusi suara + tangan/wajah ({fused_score}); kecepatan dibatasi 35%."
                        if locale == "id"
                        else f"Multimodal voice+hand+face caution ({fused_score}); speed reduced to 35%."
                    ),
                }
            )

    in_safe_zone = (
        state != "E_STOP"
        and distance > DEFAULT_SAFETY_THRESHOLDS["cautionDistanceMeters"]
        and gas_ppm < DEFAULT_SAFETY_THRESHOLDS["maxSafeGasPpm"] * 0.5
    )

    nose_x = max(0.0, min(1.0, float(face.get("noseX", 0.5))))
    arm_speed = 0.0 if state == "E_STOP" else (min(0.48, max(0.18, 0.88 - hand_speed * 0.65 - voice_distress * 0.35)) if state == "CAUTION_SLOWDOWN" else min(1.0, max(0.45, 0.88 - hand_speed * 0.65 - voice_distress * 0.35)))
    gripper_compliance = min(1.0, max(0.15, 0.68 + voice_distress * 0.28 + (0.12 if state == "E_STOP" else 0.0)))
    head_yaw = max(-1.0, min(1.0, (nose_x - 0.5) * 2.0))

    return {
        "runtime": "python-fastapi",
        "state": state,
        "allowCriticalActions": state != "E_STOP",
        "inSafeZone": in_safe_zone,
        "maxSpeedRatio": max_speed,
        "standardsApplied": ["ISO/TS 15066", "IEC 61508"],
        "triggers": triggers,
        "voiceQc": voice_qc,
        "multimodalFusion": {
            "fusedRiskScore": fused_score,
            "handSpeedVal": round(hand_speed, 4),
            "faceStressVal": round(face_stress, 4),
            "voiceDistressVal": round(voice_distress, 4),
        },
        "humanoidTargets": {
            "target_arm_speed_scale": round(arm_speed, 4),
            "target_gripper_compliance": round(gripper_compliance, 4),
            "target_head_yaw_norm": round(head_yaw, 4),
        },
    }
