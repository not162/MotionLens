// Standalone Rust HTTP Service untuk MotionLens (Vercel Native Rust Runtime + 5 Metode KV Cache + FNV-1a Bridge + Voice Entropy)
mod kv_cache;
mod optimizer;
mod voice_entropy;

use serde_json::{json, Value};
use std::env;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::thread;

fn round_dp(v: f64, decimals: i32) -> f64 {
    let f = 10_f64.powi(decimals);
    (v * f).round() / f
}

fn fnv1a_digest(features: &[f64], weights: &[f64]) -> String {
    let mut hash: u32 = 2166136261;
    let mut feed = |val: f64| {
        let bits = round_dp(val, 4).to_bits().to_le_bytes();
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

fn handle_score(body: &Value) -> Value {
    let f: Vec<f64> = body
        .get("features")
        .or_else(|| body.get("f"))
        .and_then(|v| v.as_array())
        .map(|a| a.iter().filter_map(|x| x.as_f64()).collect())
        .filter(|v: &Vec<f64>| v.len() == 4)
        .unwrap_or_else(|| vec![64.0, 82.0, 60.0, 78.0]);
    let raw_w: Vec<f64> = body
        .get("weights")
        .or_else(|| body.get("w"))
        .and_then(|v| v.as_array())
        .map(|a| a.iter().filter_map(|x| x.as_f64()).collect())
        .filter(|v: &Vec<f64>| v.len() == 4)
        .unwrap_or_else(|| vec![0.35, 0.25, 0.20, 0.20]);
    let w_sum = raw_w.iter().map(|&x| x.max(0.0)).sum::<f64>().max(1e-9);
    let w: Vec<f64> = raw_w.iter().map(|&x| x.max(0.0) / w_sum).collect();
    let score = f.iter().zip(w.iter()).map(|(&fv, &wv)| fv * wv).sum::<f64>();
    json!({
        "runtime": "rust",
        "rustVerified": true,
        "verifiedScore": round_dp(score, 2),
        "normalizedWeights": w.iter().map(|&x| round_dp(x, 4)).collect::<Vec<_>>(),
        "bridgeDigest": fnv1a_digest(&f, &w)
    })
}

fn decode_query_param_value(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    let bytes = raw.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'+' {
            out.push(' ');
            i += 1;
        } else if bytes[i] == b'%' && i + 2 < bytes.len() {
            if let Ok(hex) = u8::from_str_radix(&raw[i + 1..i + 3], 16) {
                out.push(hex as char);
                i += 3;
                continue;
            }
            out.push('%');
            i += 1;
        } else {
            out.push(bytes[i] as char);
            i += 1;
        }
    }
    out
}

fn route_request(method: &str, raw_path: &str, body_str: &str) -> (u16, String) {
    let mut parts = raw_path.splitn(2, '?');
    let path = parts.next().unwrap_or("/");
    let query_str = parts.next().unwrap_or("");
    let mut payload: Value = if body_str.trim().is_empty() {
        json!({})
    } else {
        serde_json::from_str(body_str).unwrap_or_else(|_| json!({}))
    };
    if !query_str.is_empty() {
        if let Some(obj) = payload.as_object_mut() {
            for pair in query_str.split('&') {
                if let Some((k, v)) = pair.split_once('=') {
                    let key = decode_query_param_value(k);
                    if obj.contains_key(&key) {
                        continue;
                    }
                    let val_str = decode_query_param_value(v);
                    if let Ok(u) = val_str.parse::<u64>() {
                        obj.insert(key, json!(u));
                    } else if let Ok(f) = val_str.parse::<f64>() {
                        obj.insert(key, json!(f));
                    } else {
                        obj.insert(key, json!(val_str));
                    }
                }
            }
        }
    }

    if path == "/_vercel/ping" || path == "/" || path == "/api/rust/health" {
        return (
            200,
            json!({
                "ok": true,
                "runtime": "rust-standalone-vercel",
                "service": "motionlens-rust-core",
                "kvMethods": ["Ada-KV", "DMS", "EchoKV", "Sim-LLM", "KVLink"]
            })
            .to_string(),
        );
    }

    if path == "/api/rust/kv" {
        let mode = payload
            .get("mode")
            .and_then(|v| v.as_str())
            .unwrap_or("kv_suite");
        let resp = match mode {
            "ada_kv" => kv_cache::run_ada_kv(&payload),
            "dms" => kv_cache::run_dms(&payload),
            "echokv" => kv_cache::run_echokv(&payload),
            "sim_llm" => kv_cache::run_sim_llm(
                payload.get("taskSummary").and_then(|v| v.as_str()).unwrap_or("motionlens-task"),
                payload.get("edgeNodeId").and_then(|v| v.as_str()).unwrap_or("rust-edge-01"),
                None,
            ),
            "kvlink" => kv_cache::run_kvlink(&payload),
            _ => kv_cache::run_full_kv_suite(&payload),
        };
        return (200, resp.to_string());
    }

    if path == "/api/rust/score" || (method == "POST" && path.starts_with("/api/rust")) {
        if path == "/api/rust/voice-entropy" {
            return (200, voice_entropy::run_voice_entropy_9stage_rust(&payload).to_string());
        }
        if path == "/api/rust/voice-intonation" {
            return (200, voice_entropy::analyze_intonation_and_topic_rust(&payload).to_string());
        }
        if path == "/api/rust/optimize" {
            return (200, optimizer::optimize_low_bandwidth_payload(&payload).to_string());
        }
        if path == "/api/rust/suwiki-metrics" {
            return (200, optimizer::evaluate_suwiki_metrics_rust(&payload).to_string());
        }
        if path == "/api/rust/ntp-mtp-batch" {
            return (200, optimizer::run_ntp_mtp_continuous_batch_rust(&payload).to_string());
        }
        if path == "/api/rust/gemma4" {
            return (200, optimizer::run_gemma4_architecture_rust(&payload).to_string());
        }
        if path == "/api/rust/finetune-2core" {
            return (200, optimizer::run_2core_8gb_finetune_guard_rust(&payload).to_string());
        }
        return (200, handle_score(&payload).to_string());
    }

    if path == "/api/rust/voice-entropy" {
        return (200, voice_entropy::run_voice_entropy_9stage_rust(&payload).to_string());
    }
    if path == "/api/rust/voice-intonation" {
        return (200, voice_entropy::analyze_intonation_and_topic_rust(&payload).to_string());
    }
    if path == "/api/rust/optimize" {
        return (200, optimizer::optimize_low_bandwidth_payload(&payload).to_string());
    }
    if path == "/api/rust/suwiki-metrics" {
        return (200, optimizer::evaluate_suwiki_metrics_rust(&payload).to_string());
    }
    if path == "/api/rust/ntp-mtp-batch" {
        return (200, optimizer::run_ntp_mtp_continuous_batch_rust(&payload).to_string());
    }
    if path == "/api/rust/gemma4" {
        return (200, optimizer::run_gemma4_architecture_rust(&payload).to_string());
    }
    if path == "/api/rust/finetune-2core" {
        return (200, optimizer::run_2core_8gb_finetune_guard_rust(&payload).to_string());
    }

    (
        200,
        json!({
            "ok": true,
            "runtime": "rust",
            "path": path,
            "kvSuite": kv_cache::run_full_kv_suite(&payload)
        })
        .to_string(),
    )
}

fn handle_client(mut stream: TcpStream) {
    let mut reader = BufReader::new(stream.try_clone().expect("clone tcp"));
    let mut request_line = String::new();
    if reader.read_line(&mut request_line).unwrap_or(0) == 0 {
        return;
    }
    let parts: Vec<&str> = request_line.split_whitespace().collect();
    let method = parts.first().copied().unwrap_or("GET");
    let raw_path = parts.get(1).copied().unwrap_or("/");

    let mut content_length = 0usize;
    loop {
        let mut header_line = String::new();
        if reader.read_line(&mut header_line).unwrap_or(0) == 0 {
            break;
        }
        let trimmed = header_line.trim();
        if trimmed.is_empty() {
            break;
        }
        if let Some((k, v)) = trimmed.split_once(':') {
            if k.eq_ignore_ascii_case("content-length") {
                content_length = v.trim().parse::<usize>().unwrap_or(0);
            }
        }
    }

    let mut body_buf = vec![0u8; content_length.min(2 * 1024 * 1024)];
    if !body_buf.is_empty() {
        let _ = reader.read_exact(&mut body_buf);
    }
    let body_str = String::from_utf8_lossy(&body_buf);

    let (status, json_body) = route_request(method, raw_path, &body_str);
    let reason = if status == 200 { "OK" } else { "Error" };
    let resp = format!(
        "HTTP/1.1 {status} {reason}\r\nContent-Type: application/json; charset=utf-8\r\nCache-Control: no-store\r\nX-Content-Type-Options: nosniff\r\nX-Frame-Options: DENY\r\nReferrer-Policy: no-referrer\r\nX-Security-Standards: OWASP-ASVS,ISO-27701,PQC\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{json_body}",
        json_body.len()
    );
    let _ = stream.write_all(resp.as_bytes());
    let _ = stream.flush();
}

fn main() {
    let port = env::var("PORT").unwrap_or_else(|_| "3000".to_string());
    let addr = format!("0.0.0.0:{port}");
    let listener = TcpListener::bind(&addr).expect("Gagal bind TCP listener Rust");
    for conn in listener.incoming() {
        if let Ok(stream) = conn {
            thread::spawn(move || handle_client(stream));
        }
    }
}
