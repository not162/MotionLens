use serde_json::Value;
use std::env;
use std::io::{self, Read};
use std::process;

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

// Melatih bobot skor optimal dari dataset {f:[...], y:...} menggunakan gradient descent tanpa bias.
fn train_weights_from_samples(samples: &[Value]) -> Result<[f64; 4], String> {
    if samples.is_empty() {
        return Err("Array scoringSamples kosong.".to_string());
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

    let sum: f64 = weights.iter().sum();
    if sum <= 0.0 {
        return Ok([0.25, 0.25, 0.25, 0.25]);
    }
    Ok([
        weights[0] / sum,
        weights[1] / sum,
        weights[2] / sum,
        weights[3] / sum,
    ])
}

// Mengevaluasi payload dataset RL dari endpoint GET /api/rl?action=export_rust_data.
fn evaluate_rl_dataset(parsed: &Value) -> Result<String, String> {
    let algorithm = parsed
        .get("algorithm")
        .and_then(|v| v.as_str())
        .unwrap_or("unknown");

    let episodes = parsed
        .get("episodes")
        .and_then(|v| v.as_array())
        .ok_or_else(|| "Dataset RL harus berisi array 'episodes'.".to_string())?;

    if episodes.is_empty() {
        return Err("Array 'episodes' pada dataset RL tidak boleh kosong.".to_string());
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

// Mengurai string JSON input (baik mode scoring standar maupun mode dataset RL).
fn process_json_input(raw_json: &str) -> Result<String, String> {
    let parsed: Value = serde_json::from_str(raw_json)
        .map_err(|err| format!("JSON input tidak valid: {err}"))?;

    if parsed.get("mode").and_then(|v| v.as_str()) == Some("rl_eval") || parsed.get("episodes").is_some() {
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
            eprintln!("Penggunaan RL data: curl -s <url>/api/rl?action=export_rust_data | scorer -");
            process::exit(0);
        }
        Some(arg) if arg != "-" => arg,
        _ => {
            // Membaca JSON langsung dari stdin (mendukung piping dari endpoint GET API).
            let mut buffer = String::new();
            if let Err(err) = io::stdin().read_to_string(&mut buffer) {
                eprintln!("Gagal membaca input dari stdin: {err}");
                process::exit(1);
            }
            buffer
        }
    };

    if raw_input.trim().is_empty() {
        eprintln!(
            "Kesalahan: berikan argumen JSON atau pipe JSON dari /api/rl?action=export_rust_data."
        );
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
        let out = process_json_input(input).expect("Evaluasi RL seharusnya berhasil");
        assert!(out.contains("\"mode\":\"rl_eval\""));
        assert!(out.contains("\"safetyGate\":\"PASS\""));
    }

    #[test]
    fn test_zero_weight_total_rejected() {
        let input = r#"{"f":[60,80,40,50],"w":[0,0,0,0]}"#;
        assert!(process_json_input(input).is_err());
    }
}
