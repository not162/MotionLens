"""
Modul Quality Control (QC) Suara & Penyaringan Dialek (Python Primary Engine untuk HazardBot).
Mendukung English (en), Bahasa Indonesia baku (id), serta menyaring Bahasa Jawa (jv),
Bahasa Sunda (su), dan dialek Indonesia daerah (Betawi, Medan, Timur, Makassar).
"""

from __future__ import annotations

import math
import re
from typing import Any, Dict, List

DIALECT_PROFILES = {
    "jv_ngoko": {
        "kula", "aku", "sampeyan", "kowe", "ora", "ra", "piye", "nggih", "iyo", "monggo",
        "ojo", "aja", "ning", "wis", "uwis", "arep", "mandheg", "mandeg", "tulung", "nulung",
        "alon", "mengko", "sek", "sik", "saiki", "ana", "opo", "ngene", "ngono", "meneh",
    },
    "jv_krama": {
        "panjenengan", "mboten", "boten", "pripun", "kadospundi", "inggih", "sumangga", "sampun",
        "dereng", "ajeng", "badhe", "matur", "nuwun", "sedaya", "kendel", "nyuwun", "pangapunten",
    },
    "su_lemes": {
        "abdi", "anjeun", "kumaha", "muhun", "sumuhun", "mangga", "henteu", "teu", "atos",
        "parantos", "bade", "damang", "nuhun", "hatur", "liren", "pitulung", "punten", "sareng",
    },
    "su_loma": {
        "maneh", "urang", "entong", "tong", "ulah", "atuh", "teh", "mah", "geus", "rek", "arek",
        "eureun", "tulungan", "ke", "heula", "kela", "naon", "aya", "euy", "da", "cicing",
    },
    "id_baku": {
        "saya", "anda", "tidak", "bukan", "bagaimana", "tolong", "berhenti", "hentikan", "awas",
        "bahaya", "darurat", "aman", "lanjut", "lanjutkan", "tahan", "tunggu", "periksa", "cek",
        "status", "kendali", "robot", "tangan", "wajah", "pelan", "cepat", "baik", "sekarang",
    },
    "id_betawi": {"gue", "gua", "elu", "lu", "lo", "banget", "dong", "nih", "sih", "kagak", "gak", "nggak", "gimana", "bentar"},
    "id_medan": {"kau", "awak", "kali", "bah", "cemana", "macam", "pulak", "udah", "janganlah"},
    "id_timur": {"sa", "ko", "tong", "tra", "su", "pace", "mace", "pi", "kitong", "dorang"},
    "id_makassar": {"ta", "ji", "ki", "mi", "tawwa", "kodong", "beda", "mentong", "di"},
    "en_std": {
        "stop", "halt", "emergency", "help", "danger", "hazard", "warning", "caution", "hold",
        "wait", "slow", "safe", "resume", "proceed", "reset", "override", "check", "status",
        "please", "robot", "hand", "face", "yes", "no", "okay", "alert", "abort", "clear",
    },
}

INTENT_RULES = [
    (
        "EMERGENCY_STOP",
        0.96,
        "HENTIKAN SEKARANG (DARURAT)",
        "EMERGENCY STOP NOW",
        {
            "stop", "halt", "abort", "emergency", "shutdown", "freeze",
            "berhenti", "hentikan", "darurat", "awas", "bahaya", "matiin", "matikan",
            "mandheg", "mandeg", "ojo", "kendel", "eureun", "liren", "entong", "ulah",
        },
    ),
    (
        "DISTRESS_HELP",
        0.90,
        "BUTUH PERTOLONGAN / BAHAYA",
        "DISTRESS HELP / HAZARD",
        {
            "help", "danger", "mayday", "injured", "hurt", "alarm", "fire", "leak",
            "tolong", "tolongin", "celaka", "gawat", "kebakaran", "bocor", "sakit",
            "tulung", "nulung", "pitulung", "tulungan",
        },
    ),
    (
        "CAUTION_SLOW",
        0.56,
        "PERLAMBAT / HATI-HATI",
        "SLOW DOWN / CAUTION",
        {
            "caution", "careful", "slow", "wait", "hold", "pause",
            "hati", "pelan", "tunggu", "tahan", "bentar", "sebentar",
            "alon", "mengko", "sek", "sik", "heula", "kela",
        },
    ),
    (
        "SAFE_RESUME",
        0.08,
        "AMAN / LANJUTKAN",
        "SAFE / RESUME OPERATION",
        {
            "safe", "resume", "proceed", "clear", "ok", "okay", "good", "ready",
            "aman", "lanjut", "lanjutkan", "baik", "beres", "siap",
            "nggih", "inggih", "monggo", "wis", "sampun", "muhun", "mangga", "damang",
        },
    ),
]


def screen_voice_python(
    transcript: str = "",
    acoustic: Dict[str, Any] | None = None,
    hint_locale: str = "",
    strict_en_id_only: bool = False,
) -> Dict[str, Any]:
    raw_text = str(transcript or "").strip()
    words = [w for w in re.sub(r"[^\w\s'-]", " ", raw_text.lower()).split() if w]
    joined = f" {' '.join(words)} "

    ac = acoustic or {}
    rms = max(0.0, min(1.0, float(ac.get("rms", 0.08 if words else 0.001))))
    peak = max(0.0, min(1.0, float(ac.get("peak", rms * 1.8))))
    noise_floor = max(1e-4, min(0.5, float(ac.get("noiseFloor", 0.012))))
    zcr = max(0.0, min(1.0, float(ac.get("zcr", 0.14))))
    snr_db = float(ac["snrDb"]) if "snrDb" in ac and ac["snrDb"] is not None else round(20.0 * math.log10(max(1e-4, rms) / noise_floor), 2)
    duration_ms = max(0.0, float(ac.get("durationMs", 600.0 if words else 0.0)))
    signal_passed = rms >= 0.005 and duration_ms >= 120.0 and peak < 0.99 and snr_db >= 6.0

    scores = {"en": 0.25, "id": 0.25, "jv": 0.12, "su": 0.10}
    if not words and str(hint_locale).lower().startswith("en"):
        scores["en"] += 0.9

    for w in words:
        if w in DIALECT_PROFILES["en_std"]:
            scores["en"] += 1.45
        if w in DIALECT_PROFILES["id_baku"]:
            scores["id"] += 1.35
        if w in DIALECT_PROFILES["id_betawi"] or w in DIALECT_PROFILES["id_medan"] or w in DIALECT_PROFILES["id_timur"] or w in DIALECT_PROFILES["id_makassar"]:
            scores["id"] += 1.45
        if w in DIALECT_PROFILES["jv_ngoko"]:
            scores["jv"] += 1.75
        if w in DIALECT_PROFILES["jv_krama"]:
            scores["jv"] += 1.95
        if w in DIALECT_PROFILES["su_lemes"]:
            scores["su"] += 1.85
        if w in DIALECT_PROFILES["su_loma"]:
            scores["su"] += 1.75

    for cl in ("dh", "th", "ngg", "ndh"):
        if cl in joined:
            scores["jv"] += 0.42
    for cl in ("eu", "keun"):
        if cl in joined:
            scores["su"] += 0.44

    detected_lang = max(("en", "id", "jv", "su"), key=lambda k: scores[k])
    detected_dialect = "english-standard" if detected_lang == "en" else "indonesia-baku"
    is_regional = False

    if detected_lang == "jv":
        is_regional = True
        detected_dialect = "jv-krama" if any(w in DIALECT_PROFILES["jv_krama"] for w in words) else "jv-ngoko"
    elif detected_lang == "su":
        is_regional = True
        detected_dialect = "su-lemes" if any(w in DIALECT_PROFILES["su_lemes"] for w in words) else "su-loma"
    elif any(w in DIALECT_PROFILES["id_betawi"] for w in words):
        is_regional = True
        detected_dialect = "indonesia-betawi"
    elif any(w in DIALECT_PROFILES["id_medan"] for w in words):
        is_regional = True
        detected_dialect = "indonesia-medan"
    elif any(w in DIALECT_PROFILES["id_timur"] for w in words):
        is_regional = True
        detected_dialect = "indonesia-timur"
    elif any(w in DIALECT_PROFILES["id_makassar"] for w in words):
        is_regional = True
        detected_dialect = "indonesia-makassar"

    intent = "CONVERSATIONAL" if words else "SILENT_FRAME"
    distress = 0.16 if words else 0.0
    canon_id = raw_text if words else "TIDAK ADA SUARA"
    canon_en = raw_text if words else "NO SPEECH DETECTED"

    for rule_intent, rule_distress, r_id, r_en, token_set in INTENT_RULES:
        if any(w in token_set for w in words):
            intent = rule_intent
            distress = rule_distress
            canon_id = r_id
            canon_en = r_en
            break

    distress_score = round(max(0.0, min(1.0, distress + (0.18 if rms > 0.28 and zcr > 0.22 else 0.0))), 4)
    is_critical = intent in ("EMERGENCY_STOP", "DISTRESS_HELP")

    qc_status = "ACCEPTED_CANONICAL"
    qc_action = "PASS_DIRECT"
    allowed = signal_passed
    if not signal_passed:
        qc_status = "REJECT_SILENT" if rms < 0.005 else "REJECT_LOW_SNR"
        qc_action = "REJECT_AUDIO_QUALITY"
        allowed = False
    elif is_regional:
        dialect_tag = detected_dialect.upper().replace("-", "_")
        if strict_en_id_only and not is_critical:
            qc_status = f"QUARANTINED_{dialect_tag}"
            qc_action = "FILTERED_DIALECT_QUARANTINED"
            allowed = False
        else:
            qc_status = f"SCREENED_{dialect_tag}"
            qc_action = "DIALECT_NORMALIZED_TO_EN_ID"

    return {
        "qcWorkerEngine": "python-qc-voice-filter-v1",
        "transcript": raw_text,
        "wordCount": len(words),
        "signal": {"rms": round(rms, 4), "zcr": round(zcr, 4), "snrDb": round(snr_db, 2), "passed": signal_passed},
        "detectedLanguage": detected_lang,
        "canonicalLocale": "en" if detected_lang == "en" else "id",
        "detectedDialect": detected_dialect,
        "isRegionalDialect": is_regional,
        "normalizedIntent": intent,
        "canonicalCommandId": canon_id,
        "canonicalCommandEn": canon_en,
        "distressScore": distress_score,
        "isSafetyCritical": is_critical,
        "qcStatus": qc_status,
        "qcAction": qc_action,
        "allowedForPipeline": allowed,
    }
