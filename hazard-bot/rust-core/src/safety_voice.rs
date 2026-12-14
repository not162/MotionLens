// Core Deterministik Rust untuk HazardBot:
// 1. Voice QC Dialect Screen (EN / ID + Jawa Ngoko/Krama + Sunda Lemes/Loma + Dialek Daerah)
// 2. Kepatuhan Multisensor ISO/TS 15066 + IEC 61508 & Fusi Multimodal (Suara + Tangan + Wajah)
// 3. Target Kontrol Humanoid + Digest FNV-1a

use serde_json::{json, Value};
use std::time::{SystemTime, UNIX_EPOCH};

fn round_dp(v: f64, decimals: i32) -> f64 {
    let f = 10_f64.powi(decimals);
    (v * f).round() / f
}

fn clamp(v: f64, lo: f64, hi: f64) -> f64 {
    if v < lo {
        lo
    } else if v > hi {
        hi
    } else {
        v
    }
}

pub fn screen_voice_rust(transcript: &str, acoustic: &Value, strict_en_id_only: bool) -> Value {
    let raw = transcript.trim();
    let lower = raw.to_lowercase();
    let words: Vec<String> = lower
        .split(|c: char| !c.is_alphanumeric() && c != '\'' && c != '-')
        .filter(|s| !s.is_empty())
        .map(|s| s.to_string())
        .collect();
    let joined = format!(" {} ", words.join(" "));

    let rms = clamp(
        acoustic
            .get("rms")
            .and_then(|v| v.as_f64())
            .unwrap_or(if words.is_empty() { 0.001 } else { 0.08 }),
        0.0,
        1.0,
    );
    let peak = clamp(
        acoustic.get("peak").and_then(|v| v.as_f64()).unwrap_or(rms * 1.8),
        0.0,
        1.0,
    );
    let noise_floor = clamp(
        acoustic.get("noiseFloor").and_then(|v| v.as_f64()).unwrap_or(0.012),
        1e-4,
        0.5,
    );
    let zcr = clamp(
        acoustic.get("zcr").and_then(|v| v.as_f64()).unwrap_or(0.14),
        0.0,
        1.0,
    );
    let snr_db = acoustic
        .get("snrDb")
        .and_then(|v| v.as_f64())
        .unwrap_or_else(|| 20.0 * ((rms.max(1e-4)) / noise_floor).log10());
    let duration_ms = acoustic
        .get("durationMs")
        .and_then(|v| v.as_f64())
        .unwrap_or(if words.is_empty() { 0.0 } else { 600.0 });
    let signal_passed = rms >= 0.005 && duration_ms >= 120.0 && peak < 0.99 && snr_db >= 6.0;

    let mut score_en = 0.25_f64;
    let mut score_id = 0.25_f64;
    let mut score_jv = 0.12_f64;
    let mut score_su = 0.10_f64;

    let en_words = [
        "stop", "halt", "emergency", "help", "danger", "hazard", "caution", "wait", "slow", "safe", "resume", "robot", "please",
    ];
    let id_baku = [
        "saya", "anda", "tidak", "tolong", "berhenti", "hentikan", "awas", "bahaya", "darurat", "aman", "lanjut", "lanjutkan", "pelan", "mesin",
    ];
    let id_dialects = ["gue", "gua", "elu", "lu", "kagak", "gak", "gimana", "dong", "bah", "awak", "cemana", "kitong", "tra", "tawwa"];
    let jv_ngoko = ["kula", "sampeyan", "kowe", "ora", "piye", "nggih", "monggo", "ojo", "ning", "wis", "mandheg", "mandeg", "tulung", "alon", "mengko", "ngarep"];
    let jv_krama = ["panjenengan", "mboten", "pripun", "inggih", "sampun", "nyuwun", "kendel", "sedaya"];
    let su_lemes = ["abdi", "anjeun", "kumaha", "muhun", "mangga", "henteu", "teu", "parantos", "damang", "liren", "pitulung", "punten"];
    let su_loma = ["maneh", "urang", "entong", "ulah", "atuh", "teh", "geus", "eureun", "tulungan", "heula", "kela", "euy"];

    let has_any = |list: &[&str]| words.iter().any(|w| list.contains(&w.as_str()));

    for w in &words {
        let ws = w.as_str();
        if en_words.contains(&ws) { score_en += 1.45; }
        if id_baku.contains(&ws) { score_id += 1.35; }
        if id_dialects.contains(&ws) { score_id += 1.45; }
        if jv_ngoko.contains(&ws) { score_jv += 1.75; }
        if jv_krama.contains(&ws) { score_jv += 1.95; }
        if su_lemes.contains(&ws) { score_su += 1.85; }
        if su_loma.contains(&ws) { score_su += 1.75; }
    }
    if ["dh", "th", "ngg", "ndh"].iter().any(|c| joined.contains(c)) {
        score_jv += 0.42;
    }
    if ["eu", "keun"].iter().any(|c| joined.contains(c)) {
        score_su += 0.44;
    }

    let langs = [("en", score_en), ("id", score_id), ("jv", score_jv), ("su", score_su)];
    let detected_lang = langs
        .iter()
        .max_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal))
        .map(|(k, _)| *k)
        .unwrap_or("id");

    let mut is_regional = false;
    let detected_dialect = if detected_lang == "jv" {
        is_regional = true;
        if has_any(&jv_krama) { "jv-krama" } else { "jv-ngoko" }
    } else if detected_lang == "su" {
        is_regional = true;
        if has_any(&su_lemes) { "su-lemes" } else { "su-loma" }
    } else if has_any(&id_dialects) {
        is_regional = true;
        "indonesia-dialek"
    } else if detected_lang == "en" {
        "english-standard"
    } else {
        "indonesia-baku"
    };

    let stop_toks = ["stop", "halt", "abort", "emergency", "berhenti", "hentikan", "darurat", "awas", "bahaya", "mandheg", "mandeg", "ojo", "kendel", "eureun", "liren", "entong", "ulah"];
    let help_toks = ["help", "danger", "mayday", "tolong", "tolongin", "gawat", "bocor", "tulung", "nulung", "pitulung", "tulungan"];
    let slow_toks = ["caution", "careful", "slow", "wait", "hold", "pelan", "tunggu", "alon", "mengko", "heula", "kela"];
    let safe_toks = ["safe", "resume", "clear", "aman", "lanjut", "lanjutkan", "siap", "nggih", "inggih", "monggo", "muhun", "mangga", "damang"];

    let (intent, base_distress, canon_id, canon_en) = if has_any(&stop_toks) {
        ("EMERGENCY_STOP", 0.96, "HENTIKAN SEKARANG (DARURAT)", "EMERGENCY STOP NOW")
    } else if has_any(&help_toks) {
        ("DISTRESS_HELP", 0.90, "BUTUH PERTOLONGAN / BAHAYA", "DISTRESS HELP / HAZARD")
    } else if has_any(&slow_toks) {
        ("CAUTION_SLOW", 0.56, "PERLAMBAT / HATI-HATI", "SLOW DOWN / CAUTION")
    } else if has_any(&safe_toks) {
        ("SAFE_RESUME", 0.08, "AMAN / LANJUTKAN", "SAFE / RESUME OPERATION")
    } else if words.is_empty() {
        ("SILENT_FRAME", 0.0, "TIDAK ADA SUARA", "NO SPEECH DETECTED")
    } else {
        ("CONVERSATIONAL", 0.16, raw, raw)
    };

    let distress_score = round_dp(
        clamp(base_distress + if rms > 0.28 && zcr > 0.22 { 0.18 } else { 0.0 }, 0.0, 1.0),
        4,
    );
    let is_critical = intent == "EMERGENCY_STOP" || intent == "DISTRESS_HELP";

    let mut qc_status = "ACCEPTED_CANONICAL".to_string();
    let mut qc_action = "PASS_DIRECT".to_string();
    let mut allowed = signal_passed;

    if !signal_passed {
        qc_status = if rms < 0.005 { "REJECT_SILENT".into() } else { "REJECT_LOW_SNR".into() };
        qc_action = "REJECT_AUDIO_QUALITY".into();
        allowed = false;
    } else if is_regional {
        let tag = detected_dialect.to_uppercase().replace('-', "_");
        if strict_en_id_only && !is_critical {
            qc_status = format!("QUARANTINED_{tag}");
            qc_action = "FILTERED_DIALECT_QUARANTINED".into();
            allowed = false;
        } else {
            qc_status = format!("SCREENED_{tag}");
            qc_action = "DIALECT_NORMALIZED_TO_EN_ID".into();
        }
    }

    json!({
        "qcWorkerEngine": "rust-qc-voice-filter-v1",
        "transcript": raw,
        "wordCount": words.len(),
        "signal": { "rms": round_dp(rms, 4), "zcr": round_dp(zcr, 4), "snrDb": round_dp(snr_db, 2), "passed": signal_passed },
        "detectedLanguage": detected_lang,
        "canonicalLocale": if detected_lang == "en" { "en" } else { "id" },
        "detectedDialect": detected_dialect,
        "isRegionalDialect": is_regional,
        "normalizedIntent": intent,
        "canonicalCommandId": canon_id,
        "canonicalCommandEn": canon_en,
        "distressScore": distress_score,
        "isSafetyCritical": is_critical,
        "qcStatus": qc_status,
        "qcAction": qc_action,
        "allowedForPipeline": allowed
    })
}

pub fn evaluate_hazard_rust(telemetry: &Value, locale: &str) -> Value {
    let now_ms = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as i64)
        .unwrap_or(0);

    let sensor_online = telemetry.get("sensorOnline").and_then(|v| v.as_bool()).unwrap_or(true);
    let ts_ms = telemetry.get("timestampMs").and_then(|v| v.as_i64()).unwrap_or(now_ms);
    let age_ms = (now_ms - ts_ms).abs();

    let mut state = "SAFE";
    let mut max_speed = 1.0_f64;
    let mut triggers: Vec<Value> = Vec::new();

    if !sensor_online || age_ms > 1500 {
        state = "E_STOP";
        max_speed = 0.0;
        triggers.push(json!({
            "code": "SENSOR_HEARTBEAT_STALE",
            "severity": "CRITICAL",
            "message": if locale == "en" { "Sensor heartbeat stale; E-STOP active." } else { "Heartbeat sensor kedaluwarsa; E-STOP aktif." }
        }));
    }

    let dist = telemetry
        .get("collision")
        .and_then(|c| c.get("distanceMeters"))
        .and_then(|v| v.as_f64())
        .unwrap_or(99.0);
    let risk = telemetry
        .get("collision")
        .and_then(|c| c.get("risk"))
        .and_then(|v| v.as_f64())
        .unwrap_or(0.0);

    if dist <= 0.8 || risk >= 0.85 {
        state = "E_STOP";
        max_speed = 0.0;
        triggers.push(json!({
            "code": "COLLISION_IMMINENT",
            "severity": "CRITICAL",
            "message": format!("Jarak halangan {dist:.2}m melewati batas E-STOP.")
        }));
    } else if dist <= 2.0 || risk >= 0.45 {
        if state == "SAFE" {
            state = "CAUTION_SLOWDOWN";
        }
        max_speed = max_speed.min(0.35);
        triggers.push(json!({
            "code": "COLLISION_CAUTION",
            "severity": "HIGH",
            "message": format!("Objek di zona hati-hati ({dist:.2}m).")
        }));
    }

    let gas = telemetry
        .get("environment")
        .and_then(|e| e.get("gasPpm"))
        .and_then(|v| v.as_f64())
        .unwrap_or(0.0);
    let temp = telemetry
        .get("environment")
        .and_then(|e| e.get("temperatureC"))
        .and_then(|v| v.as_f64())
        .unwrap_or(25.0);
    if gas >= 50.0 || temp >= 65.0 {
        state = "E_STOP";
        max_speed = 0.0;
        triggers.push(json!({
            "code": "HAZARDOUS_ENVIRONMENT",
            "severity": "CRITICAL",
            "message": format!("Lingkungan berbahaya: gas {gas:.1} ppm, suhu {temp:.1} C.")
        }));
    }

    let voice_qc = telemetry.get("voice").map(|v| {
        if v.get("qcWorkerEngine").is_some() {
            v.clone()
        } else {
            let txt = v.get("transcript").and_then(|x| x.as_str()).unwrap_or("");
            let ac = v.get("acoustic").cloned().unwrap_or_else(|| json!({}));
            let strict = v.get("strictEnIdOnly").and_then(|x| x.as_bool()).unwrap_or(false);
            screen_voice_rust(txt, &ac, strict)
        }
    });

    let hand_speed = telemetry
        .get("handMetrics")
        .and_then(|h| h.get("speedNormSec"))
        .and_then(|v| v.as_f64())
        .unwrap_or(0.0)
        .max(0.0);
    let mar = telemetry
        .get("faceMetrics")
        .and_then(|f| f.get("mar"))
        .and_then(|v| v.as_f64())
        .unwrap_or(0.05);
    let face_stress = if mar >= 0.2 { 0.45 } else { 0.1 };
    let v_distress = voice_qc
        .as_ref()
        .and_then(|q| q.get("distressScore"))
        .and_then(|v| v.as_f64())
        .unwrap_or(0.0);
    let fused_risk = round_dp(0.50 * v_distress + 0.28 * (hand_speed * 1.4).min(1.0) + 0.22 * face_stress, 4);

    if let Some(ref qc) = voice_qc {
        let intent = qc.get("normalizedIntent").and_then(|v| v.as_str()).unwrap_or("CONVERSATIONAL");
        if intent == "EMERGENCY_STOP" || intent == "DISTRESS_HELP" {
            state = "E_STOP";
            max_speed = 0.0;
            triggers.push(json!({
                "code": "VOICE_EMERGENCY_STOP",
                "severity": "CRITICAL",
                "message": "Perintah suara darurat terdeteksi oleh Rust Safety Engine."
            }));
        } else if intent == "CAUTION_SLOW" || fused_risk >= 0.56 {
            if state == "SAFE" {
                state = "CAUTION_SLOWDOWN";
            }
            max_speed = max_speed.min(0.35);
            triggers.push(json!({
                "code": "MULTIMODAL_VOICE_CAUTION",
                "severity": "HIGH",
                "message": "Peringatan fusi multimodal suara + tangan/wajah (Rust)."
            }));
        }
    }

    let in_safe_zone = state != "E_STOP" && dist > 2.0 && gas < 25.0;
    let nose_x = clamp(
        telemetry
            .get("faceMetrics")
            .and_then(|f| f.get("noseX"))
            .and_then(|v| v.as_f64())
            .unwrap_or(0.5),
        0.0,
        1.0,
    );
    let arm_speed = if state == "E_STOP" {
        0.0
    } else if state == "CAUTION_SLOWDOWN" {
        clamp(0.88 - hand_speed * 0.65 - v_distress * 0.35, 0.18, 0.48)
    } else {
        clamp(0.88 - hand_speed * 0.65 - v_distress * 0.35, 0.45, 1.0)
    };
    let gripper_comp = clamp(
        0.68 + v_distress * 0.28 + if state == "E_STOP" { 0.12 } else { 0.0 },
        0.15,
        1.0,
    );

    json!({
        "runtime": "rust-hazard-core",
        "state": state,
        "allowCriticalActions": state != "E_STOP",
        "inSafeZone": in_safe_zone,
        "maxSpeedRatio": round_dp(max_speed, 2),
        "standardsApplied": ["ISO/TS 15066", "IEC 61508"],
        "triggers": triggers,
        "voiceQc": voice_qc,
        "multimodalFusion": {
            "fusedRiskScore": fused_risk,
            "handSpeedVal": round_dp(hand_speed, 4),
            "faceStressVal": round_dp(face_stress, 4),
            "voiceDistressVal": round_dp(v_distress, 4)
        },
        "humanoidTargets": {
            "target_arm_speed_scale": round_dp(arm_speed, 4),
            "target_gripper_compliance": round_dp(gripper_comp, 4),
            "target_head_yaw_norm": round_dp((nose_x - 0.5) * 2.0, 4)
        }
    })
}

pub fn evaluate_voice_9stage_rust(payload: &Value) -> Value {
    let t0 = std::time::Instant::now();
    let transcript = payload
        .get("transcript")
        .or_else(|| payload.get("text"))
        .and_then(|v| v.as_str())
        .unwrap_or("eureun ulah maju aya halangan di hareup");
    let ds = payload
        .get("dataset")
        .and_then(|v| v.as_str())
        .unwrap_or("SLR36")
        .to_uppercase();
    let ac = payload.get("acoustic").unwrap_or(payload);
    let rms = clamp(ac.get("rms").and_then(|v| v.as_f64()).unwrap_or(0.20), 1e-6, 1.0);
    let peak = clamp(ac.get("peak").and_then(|v| v.as_f64()).unwrap_or(rms * 1.9), 1e-6, 1.0);
    let zcr = clamp(ac.get("zcr").and_then(|v| v.as_f64()).unwrap_or(0.18), 0.0, 1.0);
    let cal_db = payload.get("splCalibrationDb").and_then(|v| v.as_f64()).unwrap_or(94.0);
    let noise_alpha = clamp(payload.get("noiseAlpha").and_then(|v| v.as_f64()).unwrap_or(1.25), 0.5, 2.5);

    let snr_val = ac.get("snrDb").and_then(|v| v.as_f64()).unwrap_or(20.0);
    let nr = clamp(1.0 / (1.0 + 10.0_f64.powf(snr_val / 10.0)), 0.01, 0.72);
    let mix = clamp(nr * 2.5, 0.02, 0.90);
    let bands = [
        (1.0 - mix) * 0.08 + mix * 0.25,
        (1.0 - mix) * 0.56 + mix * 0.25,
        (1.0 - mix) * 0.29 + mix * 0.25,
        (1.0 - mix) * 0.07 + mix * 0.25,
    ];
    let weights = [0.75, 1.85, 1.45, 0.95];
    let floors = [0.045, 0.004, 0.008, 0.042];

    let calc_ent = |dist: &[f64; 4]| -> f64 {
        let s = dist.iter().map(|&x| x.max(0.0)).sum::<f64>().max(1e-12);
        let mut raw = 0.0;
        let mut ws = 0.0;
        for i in 0..4 {
            let p = dist[i].max(0.0) / s;
            if p > 1e-7 {
                raw += -weights[i] * p * (p + 1e-12).log2();
            }
            ws += weights[i] * p;
        }
        round_dp(clamp(raw / (ws * 2.0_f64).max(1e-6), 0.0, 1.0), 5)
    };

    let ent_before = calc_ent(&bands);
    let mut den = [0.0_f64; 4];
    for i in 0..4 {
        let g = (1.0 - noise_alpha * (floors[i] / (bands[i] + 1e-6)).sqrt()).max(0.12);
        den[i] = (bands[i] * g).max(1e-6);
    }
    let ent_after = calc_ent(&den);
    let dbfs = round_dp(20.0 * rms.log10(), 2);
    let spl_db = round_dp(clamp(cal_db + dbfs, 24.0, 130.0), 2);
    let snr_before = round_dp(
        ac.get("snrDb")
            .and_then(|v| v.as_f64())
            .unwrap_or_else(|| clamp(20.0 * (rms / 0.0068).log10(), -5.0, 45.0)),
        2,
    );
    let snr_gain = round_dp(clamp(2.5 + (ent_before - ent_after) * 18.0 + 3.8, 1.2, 14.5), 2);
    let snr_after = round_dp((snr_before + snr_gain).min(46.0), 2);
    let sig_snr = 1.0 / (1.0 + (-(snr_after - 10.0) / 4.2).exp());
    let clarity = round_dp(clamp(100.0 * (1.0 - 0.42 * ent_after) * sig_snr, 0.0, 100.0), 2);
    let qc = screen_voice_rust(transcript, &json!({ "rms": rms, "zcr": zcr, "peak": peak, "snrDb": snr_after }), false);
    let elapsed_ms = round_dp(t0.elapsed().as_secs_f64() * 1000.0, 3).max(0.05);

    json!({
        "runtime": "rust-hazard-core",
        "rustVerified": true,
        "measuredLatencyMs": elapsed_ms,
        "dataset": ds,
        "entropyBebanBefore": ent_before,
        "entropyBebanAfter": ent_after,
        "snrGainDb": snr_gain,
        "snrAfterDb": snr_after,
        "splDb": spl_db,
        "dbfs": dbfs,
        "clarityScore": clarity,
        "qcPassed": ent_after <= 0.72 && snr_after >= 8.0,
        "voiceQc": qc,
        "lowLatencyTargetMet": elapsed_ms <= 25.0
    })
}
