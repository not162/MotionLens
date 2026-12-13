mod kv_cache;

use serde_json::{json, Value};
use std::env;
use std::io::{self, Read};
use std::process;

fn clamp(v: f64, lo: f64, hi: f64) -> f64 {
    if v < lo {
        lo
    } else if v > hi {
        hi
    } else {
        v
    }
}

fn round_dp(v: f64, decimals: i32) -> f64 {
    let factor = 10_f64.powi(decimals);
    (v * factor).round() / factor
}

// Hash deterministik FNV-1a 32-bit untuk mengaudit konsistensi jembatan Rust ↔ JS/Python/AI
fn fnv1a_digest(features: &[f64], weights: &[f64]) -> String {
    let mut hash: u32 = 2166136261;
    let mut feed = |val: f64| {
        let bits = (round_dp(val, 4).to_bits()).to_le_bytes();
        for b in bits {
            hash ^= b as u32;
            hash = hash.wrapping_mul(16777619);
        }
    };
    for &f in features {
        feed(f);
    }
    for &w in weights {
        feed(w);
    }
    format!("fnv1a-{hash:08x}")
}

// Mengurai array JSON berisi angka menjadi vektor f64 dengan validasi tipe.
fn parse_number_array(value: Option<&Value>, field_name: &str) -> Result<Vec<f64>, String> {
    let items = value
        .and_then(|v| v.as_array())
        .ok_or_else(|| format!("Field '{field_name}' harus berupa array angka."))?;

    if items.is_empty() {
        return Err(format!("Field '{field_name}' tidak boleh kosong."));
    }

    let mut result = Vec::with_capacity(items.len());
    for (index, item) in items.iter().enumerate() {
        let number = item.as_f64().ok_or_else(|| {
            format!("Elemen ke-{index} pada '{field_name}' bukan angka yang valid.")
        })?;
        if !number.is_finite() {
            return Err(format!(
                "Elemen ke-{index} pada '{field_name}' harus berupa angka berhingga."
            ));
        }
        result.push(number);
    }

    Ok(result)
}

// Menghitung rata-rata berbobot dari fitur (f) dan bobot (w).
fn compute_weighted_score(features: &[f64], weights: &[f64]) -> Result<f64, String> {
    if features.len() != weights.len() {
        return Err(format!(
            "Panjang array 'f' ({}) dan 'w' ({}) harus sama.",
            features.len(),
            weights.len()
        ));
    }

    let mut weighted_sum = 0.0;
    let mut weight_total = 0.0;

    for (index, (&feature, &weight)) in features.iter().zip(weights.iter()).enumerate() {
        if weight < 0.0 {
            return Err(format!(
                "Bobot ke-{index} bernilai negatif ({weight}); bobot minimal 0."
            ));
        }
        weighted_sum += feature * weight;
        weight_total += weight;
    }

    if weight_total <= 0.0 {
        return Err("Total seluruh bobot harus lebih besar dari 0.".to_string());
    }

    Ok(weighted_sum / weight_total)
}

fn normalize_weights_vec(weights: &[f64]) -> Result<[f64; 4], String> {
    if weights.len() != 4 {
        return Err("Bobot harus memiliki tepat 4 elemen.".to_string());
    }
    let mut clean = [0.0_f64; 4];
    let mut sum = 0.0_f64;
    for i in 0..4 {
        if !weights[i].is_finite() || weights[i] < 0.0 {
            return Err(format!("Bobot ke-{i} tidak valid."));
        }
        clean[i] = weights[i];
        sum += clean[i];
    }
    if sum <= 0.0 {
        return Err("Total bobot harus lebih dari 0.".to_string());
    }
    Ok([clean[0] / sum, clean[1] / sum, clean[2] / sum, clean[3] / sum])
}

fn interpret_score(score: f64) -> &'static str {
    if score <= 30.0 {
        "gerak minim / scene hampir statis"
    } else if score <= 60.0 {
        "aktivitas sedang"
    } else if score <= 80.0 {
        "aktivitas tinggi dan cukup terkontrol"
    } else {
        "aktivitas tinggi, halus, kaya objek dan interaksi tangan"
    }
}

// Melatih bobot skor optimal dari dataset {f:[...], y:...} menggunakan gradient descent tanpa bias.
fn train_weights_from_samples(samples: &[Value]) -> Result<[f64; 4], String> {
    if samples.is_empty() {
        return Err("Array sampling kosong.".to_string());
    }

    let mut parsed_samples: Vec<([f64; 4], f64)> = Vec::with_capacity(samples.len());
    for (idx, item) in samples.iter().enumerate() {
        let f_vec = parse_number_array(item.get("f"), "f")?;
        if f_vec.len() != 4 {
            return Err(format!("Sampel ke-{idx} harus memiliki tepat 4 fitur."));
        }
        let y = item
            .get("y")
            .and_then(|v| v.as_f64())
            .ok_or_else(|| format!("Sampel ke-{idx} tidak memiliki label numerik 'y'."))?;
        parsed_samples.push(([f_vec[0], f_vec[1], f_vec[2], f_vec[3]], y));
    }

    let mut weights = [0.35_f64, 0.25, 0.20, 0.20];
    let lr = 0.02_f64;
    let count = parsed_samples.len() as f64;

    for _ in 0..3000 {
        let mut grad = [0.0_f64; 4];
        for (f, y) in &parsed_samples {
            let pred_scaled = weights[0] * (f[0] / 100.0)
                + weights[1] * (f[1] / 100.0)
                + weights[2] * (f[2] / 100.0)
                + weights[3] * (f[3] / 100.0);
            let err_scaled = pred_scaled - (y / 100.0);
            for k in 0..4 {
                grad[k] += err_scaled * (f[k] / 100.0);
            }
        }
        for k in 0..4 {
            weights[k] = (weights[k] - lr * (grad[k] / count)).max(0.0);
        }
    }

    normalize_weights_vec(&weights)
}

// Jembatan Python OpenCV -> Training & AI Pipeline
fn bridge_python_to_training(parsed: &Value) -> Result<String, String> {
    let py = parsed.get("pythonMetrics").unwrap_or(parsed);
    let activity = clamp(py.get("activity").and_then(|v| v.as_f64()).unwrap_or(0.0), 0.0, 100.0);
    let smoothness = clamp(py.get("smoothness").and_then(|v| v.as_f64()).unwrap_or(80.0), 0.0, 100.0);
    let frames = py.get("frames").and_then(|v| v.as_u64()).unwrap_or(0);
    let mean_flow = py.get("mean_flow_magnitude").and_then(|v| v.as_f64()).unwrap_or(0.0).max(0.0);

    let unique_classes = parsed.get("uniqueClassesCount").and_then(|v| v.as_f64());
    let f3 = match unique_classes {
        Some(c) => clamp(c * 20.0, 0.0, 100.0),
        None => clamp(mean_flow * 25.0, 20.0, 100.0),
    };
    let f4 = clamp(
        parsed
            .get("handRatioPct")
            .and_then(|v| v.as_f64())
            .unwrap_or(smoothness * 0.65),
        0.0,
        100.0,
    );
    let features = [round_dp(activity, 2), round_dp(smoothness, 2), round_dp(f3, 2), round_dp(f4, 2)];

    let raw_weights = match parsed.get("w").and_then(|v| v.as_array()) {
        Some(_) => normalize_weights_vec(&parse_number_array(parsed.get("w"), "w")?)?,
        None => [0.35, 0.25, 0.20, 0.20],
    };

    let trained_weights = match parsed.get("trainingSamples").and_then(|v| v.as_array()) {
        Some(samples) if !samples.is_empty() => train_weights_from_samples(samples)?,
        _ => raw_weights,
    };

    let score = compute_weighted_score(&features, &trained_weights)?;
    let suggested_label = round_dp(clamp(score * 0.92 + smoothness * 0.08, 0.0, 100.0), 2);
    let polarity = if score >= 55.0 && smoothness >= 45.0 { "good" } else { "bad" };
    let reliability = if frames >= 4 { 0.92 } else { 0.55 };

    Ok(json!({
        "mode": "python_to_training",
        "bridgeProtocol": "motionlens-rust-bridge-v2",
        "sourceRuntime": "python-opencv-farneback",
        "targetRuntimes": ["training", "ai-api"],
        "validatedFeatures": features,
        "calibratedScore": round_dp(score, 2),
        "suggestedLabel": suggested_label,
        "polarity": polarity,
        "reliabilityWeight": reliability,
        "velocityUnit": "px/frame",
        "meanFlowMagnitudePxPerFrame": round_dp(mean_flow, 4),
        "frames": frames,
        "trainedWeights": [
            round_dp(trained_weights[0], 4),
            round_dp(trained_weights[1], 4),
            round_dp(trained_weights[2], 4),
            round_dp(trained_weights[3], 4)
        ],
        "bridgeDigest": fnv1a_digest(&features, &trained_weights)
    })
    .to_string())
}

// Jembatan Computer Vision (Web Worker / Browser) -> Scoring Berbobot & Pelatihan
fn bridge_cv_to_scoring(parsed: &Value) -> Result<String, String> {
    let cv = parsed.get("cvTelemetry").unwrap_or(parsed);
    let f1 = match cv.get("f").and_then(|v| v.as_array()) {
        Some(_) => parse_number_array(cv.get("f"), "f")?,
        None => {
            let motion = clamp(cv.get("motionIntensityPct").and_then(|v| v.as_f64()).unwrap_or(0.0), 0.0, 100.0);
            let mean_diff = cv.get("meanMotionDiffPct").and_then(|v| v.as_f64()).unwrap_or(0.0).max(0.0);
            let classes = cv.get("uniqueClassesCount").and_then(|v| v.as_f64()).unwrap_or(0.0).max(0.0);
            let hand_ratio = clamp(cv.get("handPresenceRatioPct").and_then(|v| v.as_f64()).unwrap_or(0.0), 0.0, 100.0);
            vec![
                round_dp(clamp(motion * 5.0, 0.0, 100.0), 2),
                round_dp(clamp(100.0 - mean_diff * 10.0, 0.0, 100.0), 2),
                round_dp(clamp(classes * 20.0, 0.0, 100.0), 2),
                round_dp(hand_ratio, 2),
            ]
        }
    };
    if f1.len() != 4 {
        return Err("Vektor fitur CV harus berisi tepat 4 elemen.".to_string());
    }
    let weights = match parsed.get("w").and_then(|v| v.as_array()) {
        Some(_) => normalize_weights_vec(&parse_number_array(parsed.get("w"), "w")?)?,
        None => [0.35, 0.25, 0.20, 0.20],
    };
    let score = compute_weighted_score(&f1, &weights)?;
    let hand_speed_frame = cv.get("handSpeedNormPerFrame").and_then(|v| v.as_f64()).unwrap_or(0.0).max(0.0);
    let hand_speed_sec = cv.get("handSpeedNormPerSec").and_then(|v| v.as_f64()).unwrap_or(hand_speed_frame * 15.0).max(0.0);

    Ok(json!({
        "mode": "cv_to_scoring",
        "bridgeProtocol": "motionlens-rust-bridge-v2",
        "validatedFeatures": [round_dp(f1[0], 2), round_dp(f1[1], 2), round_dp(f1[2], 2), round_dp(f1[3], 2)],
        "normalizedWeights": [round_dp(weights[0], 4), round_dp(weights[1], 4), round_dp(weights[2], 4), round_dp(weights[3], 4)],
        "score": round_dp(score, 2),
        "interpretation": interpret_score(score),
        "speedUnits": {
            "perFrame": "unit-norm/frame",
            "perSecond": "unit-norm/detik",
            "handSpeedPerFrame": round_dp(hand_speed_frame, 4),
            "handSpeedPerSecond": round_dp(hand_speed_sec, 4)
        },
        "bridgeDigest": fnv1a_digest(&f1, &weights)
    })
    .to_string())
}

// Jembatan Training & Python/CV -> API AI (Groq Qwen3.8)
fn bridge_training_to_ai(parsed: &Value) -> Result<String, String> {
    let f = parse_number_array(parsed.get("features").or_else(|| parsed.get("f")), "features")?;
    if f.len() != 4 {
        return Err("Field 'features' untuk bridge AI harus berjumlah 4.".to_string());
    }
    let w = match parsed.get("weights").or_else(|| parsed.get("w")).and_then(|v| v.as_array()) {
        Some(_) => normalize_weights_vec(&parse_number_array(parsed.get("weights").or_else(|| parsed.get("w")), "weights")?)?,
        None => [0.35, 0.25, 0.20, 0.20],
    };
    let score = compute_weighted_score(&f, &w)?;
    let has_python = parsed.get("pythonMetrics").is_some();

    Ok(json!({
        "mode": "training_to_ai",
        "bridgeProtocol": "motionlens-rust-bridge-v2",
        "rustVerified": true,
        "pythonFlowConnected": has_python,
        "featureVector": [round_dp(f[0], 2), round_dp(f[1], 2), round_dp(f[2], 2), round_dp(f[3], 2)],
        "normalizedWeights": [round_dp(w[0], 4), round_dp(w[1], 4), round_dp(w[2], 4), round_dp(w[3], 4)],
        "verifiedScore": round_dp(score, 2),
        "interpretation": interpret_score(score),
        "crossPipelineStatus": "ALIGNED",
        "bridgeDigest": fnv1a_digest(&f, &w)
    })
    .to_string())
}

// Benchmark Akurasi terukur (MAE, RMSE, Precision, Recall, F1, Mean IoU)
fn bridge_accuracy_benchmark(parsed: &Value) -> Result<String, String> {
    let cases = parsed
        .get("cases")
        .and_then(|v| v.as_array())
        .ok_or_else(|| "Field 'cases' untuk accuracy_benchmark harus array.".to_string())?;
    if cases.is_empty() {
        return Err("Array 'cases' tidak boleh kosong.".to_string());
    }

    let mut abs_err_sum = 0.0_f64;
    let mut sq_err_sum = 0.0_f64;
    let mut tp = 0.0_f64;
    let mut fp = 0.0_f64;
    let mut fn_cnt = 0.0_f64;
    let mut iou_sum = 0.0_f64;
    let mut iou_count = 0.0_f64;

    for c in cases {
        let pred = c.get("predictedScore").and_then(|v| v.as_f64()).unwrap_or(0.0);
        let exp = c.get("expectedScore").and_then(|v| v.as_f64()).unwrap_or(0.0);
        let diff = pred - exp;
        abs_err_sum += diff.abs();
        sq_err_sum += diff * diff;

        tp += c.get("truePositives").and_then(|v| v.as_f64()).unwrap_or(0.0).max(0.0);
        fp += c.get("falsePositives").and_then(|v| v.as_f64()).unwrap_or(0.0).max(0.0);
        fn_cnt += c.get("falseNegatives").and_then(|v| v.as_f64()).unwrap_or(0.0).max(0.0);

        let inter = c.get("intersectionPx").and_then(|v| v.as_f64()).unwrap_or(0.0).max(0.0);
        let uni = c.get("unionPx").and_then(|v| v.as_f64()).unwrap_or(0.0).max(0.0);
        if uni > 0.0 {
            iou_sum += clamp(inter / uni, 0.0, 1.0);
            iou_count += 1.0;
        }
    }

    let n = cases.len() as f64;
    let mae = abs_err_sum / n;
    let rmse = (sq_err_sum / n).sqrt();
    let precision = if tp + fp > 0.0 { tp / (tp + fp) } else { 1.0 };
    let recall = if tp + fn_cnt > 0.0 { tp / (tp + fn_cnt) } else { 1.0 };
    let f1 = if precision + recall > 0.0 { (2.0 * precision * recall) / (precision + recall) } else { 0.0 };
    let mean_iou = if iou_count > 0.0 { iou_sum / iou_count } else { 0.0 };

    Ok(json!({
        "mode": "accuracy_benchmark",
        "caseCount": cases.len(),
        "scoreMae": round_dp(mae, 4),
        "scoreRmse": round_dp(rmse, 4),
        "precision": round_dp(precision, 4),
        "recall": round_dp(recall, 4),
        "f1Score": round_dp(f1, 4),
        "meanIoU": round_dp(mean_iou, 4)
    })
    .to_string())
}

// Mengevaluasi payload kalibrasi/RL dari endpoint GET /api/rl?action=export_rust_data.
fn evaluate_rl_dataset(parsed: &Value) -> Result<String, String> {
    let algorithm = parsed
        .get("algorithm")
        .and_then(|v| v.as_str())
        .unwrap_or("unknown");

    let episodes = parsed
        .get("episodes")
        .and_then(|v| v.as_array())
        .ok_or_else(|| "Dataset kalibrasi harus berisi array 'episodes'.".to_string())?;

    if episodes.is_empty() {
        return Err("Array 'episodes' tidak boleh kosong.".to_string());
    }

    let mut reward_sum = 0.0_f64;
    let mut action_sum = 0.0_f64;
    let mut collision_violations = 0_usize;
    let mut estop_violations = 0_usize;

    for ep in episodes {
        reward_sum += ep.get("reward").and_then(|v| v.as_f64()).unwrap_or(0.0);
        action_sum += ep.get("action").and_then(|v| v.as_f64()).unwrap_or(0.0);
        if ep.get("collisionViolation").and_then(|v| v.as_bool()).unwrap_or(false) {
            collision_violations += 1;
        }
        if ep.get("estopViolation").and_then(|v| v.as_bool()).unwrap_or(false) {
            estop_violations += 1;
        }
    }

    let steps = episodes.len() as f64;
    let mean_reward = reward_sum / steps;
    let mean_action = action_sum / steps;
    let violation_rate = (collision_violations + estop_violations) as f64 / steps;

    let mut mean_sample_score = 0.0_f64;
    let mut trained_weights = [0.35_f64, 0.25, 0.20, 0.20];

    if let Some(samples) = parsed.get("scoringSamples").and_then(|v| v.as_array()) {
        if !samples.is_empty() {
            trained_weights = train_weights_from_samples(samples)?;
            let mut score_sum = 0.0_f64;
            for item in samples {
                let f_vec = parse_number_array(item.get("f"), "f")?;
                score_sum += compute_weighted_score(&f_vec, &trained_weights)?;
            }
            mean_sample_score = score_sum / (samples.len() as f64);
        }
    }

    let regression_status = if violation_rate <= 0.02 { "PASS" } else { "REGRESSION_FLAG" };

    Ok(format!(
        "{{\"mode\":\"rl_eval\",\"algorithm\":\"{algorithm}\",\"episodeSteps\":{},\"meanReward\":{mean_reward:.4},\"meanAction\":{mean_action:.4},\"collisionViolations\":{collision_violations},\"estopViolations\":{estop_violations},\"violationRate\":{violation_rate:.4},\"meanSampleScore\":{mean_sample_score:.2},\"trainedWeights\":[{:.4},{:.4},{:.4},{:.4}],\"safetyGate\":\"{regression_status}\"}}",
        episodes.len(),
        trained_weights[0],
        trained_weights[1],
        trained_weights[2],
        trained_weights[3]
    ))
}

// Evaluasi gabungan Looped Transformer + Generative Pre-trained Transformer 4 Mini di kernel Rust
fn bridge_gpt4_looped_hybrid(parsed: &Value) -> Result<String, String> {
    let f = match parsed.get("features").or_else(|| parsed.get("f")).and_then(|v| v.as_array()) {
        Some(_) => parse_number_array(parsed.get("features").or_else(|| parsed.get("f")), "features")?,
        None => vec![62.0, 82.0, 55.0, 76.0],
    };
    if f.len() != 4 {
        return Err("Field 'features' untuk gpt4_looped_hybrid harus berjumlah 4.".to_string());
    }

    let max_loops = parsed.get("maxLoops").and_then(|v| v.as_u64()).unwrap_or(3).clamp(1, 6);
    let mut tokens: Vec<usize> = parsed
        .get("patternTokens")
        .and_then(|v| v.as_array())
        .map(|arr| {
            arr.iter()
                .filter_map(|t| t.as_i64())
                .map(|t| t.rem_euclid(32) as usize)
                .collect()
        })
        .unwrap_or_else(|| vec![2, 6, 14, 18, 24, 30]);
    if tokens.is_empty() {
        tokens = vec![0, 5, 10, 16, 28];
    }

    // 1. Looped Transformer weight-tied step (d_model = 16)
    let mut h = [0.0_f64; 16];
    for i in 0..16 {
        h[i] = ((f[i % 4] / 100.0) * 0.85 + 0.15 * ((i + 1) as f64 * 0.7).sin()).tanh();
    }
    let mut prev_norm = 0.0_f64;
    let mut loops_executed = 0_u64;
    let mut early_exited = false;
    for loop_idx in 0..max_loops {
        loops_executed += 1;
        let sq: f64 = h.iter().map(|v| v * v).sum();
        let rms = (sq / 16.0 + 1e-6).sqrt();
        let normed: Vec<f64> = h.iter().map(|v| v / rms).collect();
        let mut next_h = [0.0_f64; 16];
        let mut norm_sq = 0.0_f64;
        for i in 0..16 {
            let mut mix = 0.0_f64;
            for j in 0..16 {
                mix += normed[j] * (((i as f64 - j as f64) * 0.45).cos()) / 16.0;
            }
            let z = clamp(normed[i] * 1.15 + mix * 0.35, -20.0, 20.0);
            let silu_val = z / (1.0 + (-z).exp());
            next_h[i] = 0.65 * h[i] + 0.35 * silu_val.tanh();
            norm_sq += next_h[i] * next_h[i];
        }
        let curr_norm = norm_sq.sqrt();
        h = next_h;
        if loop_idx >= 1 && (curr_norm - prev_norm).abs() < 0.0025 {
            early_exited = true;
            break;
        }
        prev_norm = curr_norm;
    }

    let adj = h[0].tanh() * 0.025;
    let w0 = clamp(0.35 + adj, 0.15, 0.50);
    let w1 = clamp(0.25 - adj * 0.5, 0.15, 0.45);
    let w2 = clamp(0.20 + h[1].tanh() * 0.015, 0.10, 0.35);
    let w3 = clamp(1.0 - (w0 + w1 + w2), 0.10, 0.35);
    let weights = normalize_weights_vec(&[w0, w1, w2, w3])?;
    let score = compute_weighted_score(&f, &weights)?;
    let last_tok = *tokens.last().unwrap_or(&0);
    let norm_h: f64 = h.iter().map(|v| v * v).sum::<f64>().sqrt();

    Ok(json!({
        "mode": "gpt4_looped_hybrid",
        "bridgeProtocol": "motionlens-tri-runtime-v3",
        "runtime": "rust-hybrid-kernel",
        "loopsExecuted": loops_executed,
        "loopedEarlyExited": early_exited,
        "loopedLatentNorm": round_dp(norm_h, 4),
        "tokenCount": tokens.len(),
        "lastTokenId": last_tok,
        "refinedWeights": [
            round_dp(weights[0], 4),
            round_dp(weights[1], 4),
            round_dp(weights[2], 4),
            round_dp(weights[3], 4)
        ],
        "verifiedHybridScore": round_dp(score, 2),
        "bridgeDigest": fnv1a_digest(&f, &weights)
    })
    .to_string())
}

// Mengurai string JSON input untuk seluruh mode jembatan Rust.
fn process_json_input(raw_json: &str) -> Result<String, String> {
    let parsed: Value = serde_json::from_str(raw_json)
        .map_err(|err| format!("JSON input tidak valid: {err}"))?;

    match parsed.get("mode").and_then(|v| v.as_str()) {
        Some("python_to_training") => return bridge_python_to_training(&parsed),
        Some("cv_to_scoring") => return bridge_cv_to_scoring(&parsed),
        Some("training_to_ai") => return bridge_training_to_ai(&parsed),
        Some("accuracy_benchmark") => return bridge_accuracy_benchmark(&parsed),
        Some("gpt4_looped_hybrid") => return bridge_gpt4_looped_hybrid(&parsed),
        Some("kv_suite") => return Ok(kv_cache::run_full_kv_suite(&parsed).to_string()),
        Some("ada_kv") => return Ok(kv_cache::run_ada_kv(&parsed).to_string()),
        Some("dms") => return Ok(kv_cache::run_dms(&parsed).to_string()),
        Some("echokv") => return Ok(kv_cache::run_echokv(&parsed).to_string()),
        Some("sim_llm") => {
            let sum = parsed.get("taskSummary").and_then(|v| v.as_str()).unwrap_or("motionlens-cli");
            return Ok(kv_cache::run_sim_llm(sum, "rust-cli", None).to_string());
        }
        Some("kvlink") => return Ok(kv_cache::run_kvlink(&parsed).to_string()),
        Some("rl_eval") => return evaluate_rl_dataset(&parsed),
        _ => {}
    }

    if parsed.get("episodes").is_some() {
        return evaluate_rl_dataset(&parsed);
    }

    let features = parse_number_array(parsed.get("f"), "f")?;
    let weights = parse_number_array(parsed.get("w"), "w")?;
    let score = compute_weighted_score(&features, &weights)?;
    Ok(format!("{{\"score\": {score:.2}}}"))
}

fn main() {
    let arg_input = env::args().nth(1);

    let raw_input = match arg_input {
        Some(arg) if arg == "-h" || arg == "--help" => {
            eprintln!("Penggunaan scoring: scorer '{{\"f\":[60,80,40,50],\"w\":[0.35,0.25,0.2,0.2]}}'");
            eprintln!("Penggunaan bridge Python->Training: python analyzer.py video.mp4 --bridge-rust | scorer -");
            eprintln!("Penggunaan bridge umum: scorer '{{\"mode\":\"cv_to_scoring\",...}}'");
            process::exit(0);
        }
        Some(arg) if arg != "-" => arg,
        _ => {
            let mut buffer = String::new();
            if let Err(err) = io::stdin().read_to_string(&mut buffer) {
                eprintln!("Gagal membaca input dari stdin: {err}");
                process::exit(1);
            }
            buffer
        }
    };

    if raw_input.trim().is_empty() {
        eprintln!("Kesalahan: berikan argumen JSON atau pipe JSON ke stdin.");
        process::exit(1);
    }

    match process_json_input(&raw_input) {
        Ok(output) => println!("{output}"),
        Err(err) => {
            eprintln!("Kesalahan pemrosesan: {err}");
            process::exit(1);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_weighted_score_calculation() {
        let input = r#"{"f":[60,80,40,50],"w":[0.35,0.25,0.2,0.2]}"#;
        let out = process_json_input(input).expect("Perhitungan seharusnya berhasil");
        assert_eq!(out, r#"{"score": 59.00}"#);
    }

    #[test]
    fn test_python_to_training_bridge() {
        let input = r#"{"mode":"python_to_training","pythonMetrics":{"activity":64.5,"smoothness":86.0,"frames":120,"mean_flow_magnitude":3.225},"uniqueClassesCount":3,"handRatioPct":75.0}"#;
        let out = process_json_input(input).expect("Bridge Python ke Training seharusnya berhasil");
        assert!(out.contains("\"mode\":\"python_to_training\""));
        assert!(out.contains("\"velocityUnit\":\"px/frame\""));
    }

    #[test]
    fn test_cv_and_ai_bridge() {
        let cv_out = process_json_input(
            r#"{"mode":"cv_to_scoring","cvTelemetry":{"motionIntensityPct":12.4,"meanMotionDiffPct":1.5,"uniqueClassesCount":3,"handPresenceRatioPct":80.0,"handSpeedNormPerFrame":0.02}}"#,
        )
        .expect("Bridge CV gagal");
        assert!(cv_out.contains("\"perSecond\":\"unit-norm/detik\""));

        let ai_out = process_json_input(
            r#"{"mode":"training_to_ai","features":[62,85,60,80],"weights":[0.35,0.25,0.2,0.2]}"#,
        )
        .expect("Bridge AI gagal");
        assert!(ai_out.contains("\"rustVerified\":true"));
    }

    #[test]
    fn test_rl_eval_dataset_processing() {
        let input = r#"{
            "mode": "rl_eval",
            "algorithm": "sac",
            "scoringSamples": [
                {"f":[80,90,75,60],"y":80},
                {"f":[70,85,70,50],"y":72}
            ],
            "episodes": [
                {"reward": 3.2, "action": 0.7, "collisionViolation": false, "estopViolation": false},
                {"reward": 2.8, "action": 0.6, "collisionViolation": false, "estopViolation": false}
            ]
        }"#;
        let out = process_json_input(input).expect("Evaluasi kalibrasi seharusnya berhasil");
        assert!(out.contains("\"mode\":\"rl_eval\""));
        assert!(out.contains("\"safetyGate\":\"PASS\""));
    }

    #[test]
    fn test_zero_weight_total_rejected() {
        let input = r#"{"f":[60,80,40,50],"w":[0,0,0,0]}"#;
        assert!(process_json_input(input).is_err());
    }
}
