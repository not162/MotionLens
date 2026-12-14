// Standalone Rust Core Service untuk HazardBot (Vercel Native Rust Runtime)
// Menangani evaluasi keselamatan ISO/TS 15066 + IEC 61508, QC Suara & Dialek, Target Humanoid, dan 5 Metode KV Cache.
mod kv_cache;
mod safety_voice;

use serde_json::{json, Value};
use std::env;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::thread;

fn route_request(_method: &str, raw_path: &str, body_str: &str) -> (u16, String) {
    let path = raw_path.split('?').next().unwrap_or("/");
    let payload: Value = if body_str.trim().is_empty() {
        json!({})
    } else {
        serde_json::from_str(body_str).unwrap_or_else(|_| json!({}))
    };

    if path == "/_vercel/ping" || path == "/" || path == "/api/rust/health" {
        return (
            200,
            json!({
                "ok": true,
                "runtime": "rust-standalone-vercel",
                "service": "hazard-bot-rust-core",
                "standards": ["ISO/TS 15066", "IEC 61508"],
                "kvMethods": ["Ada-KV", "DMS", "EchoKV", "Sim-LLM", "KVLink"]
            })
            .to_string(),
        );
    }

    if path == "/api/rust/hazard/evaluate" {
        let telemetry = payload.get("telemetry").unwrap_or(&payload);
        let locale = payload.get("locale").and_then(|v| v.as_str()).unwrap_or("id");
        let safety = safety_voice::evaluate_hazard_rust(telemetry, locale);
        return (200, safety.to_string());
    }

    if path == "/api/rust/voice/qc" {
        let transcript = payload
            .get("transcript")
            .or_else(|| payload.get("text"))
            .and_then(|v| v.as_str())
            .unwrap_or("");
        let acoustic = payload.get("acoustic").cloned().unwrap_or_else(|| json!({}));
        let strict = payload
            .get("strictEnIdOnly")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        let res = safety_voice::screen_voice_rust(transcript, &acoustic, strict);
        return (200, res.to_string());
    }

    if path == "/api/rust/voice/9stage" {
        let res = safety_voice::evaluate_voice_9stage_rust(&payload);
        return (200, res.to_string());
    }

    if path == "/api/rust/kv" {
        let mode = payload
            .get("mode")
            .and_then(|v| v.as_str())
            .unwrap_or("kv_suite");
        let res = match mode {
            "ada_kv" => kv_cache::run_ada_kv(&payload),
            "dms" => kv_cache::run_dms(&payload),
            "echokv" => kv_cache::run_echokv(&payload),
            "sim_llm" => kv_cache::run_sim_llm(
                payload.get("taskSummary").and_then(|v| v.as_str()).unwrap_or("hazardbot-edge"),
                payload.get("edgeNodeId").and_then(|v| v.as_str()).unwrap_or("rust-hazard-01"),
                None,
            ),
            "kvlink" => kv_cache::run_kvlink(&payload),
            _ => kv_cache::run_full_kv_suite(&payload),
        };
        return (200, res.to_string());
    }

    (
        200,
        json!({
            "ok": true,
            "runtime": "rust-hazard-core",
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
    let resp = format!(
        "HTTP/1.1 {status} OK\r\nContent-Type: application/json; charset=utf-8\r\nCache-Control: no-store\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{json_body}",
        json_body.len()
    );
    let _ = stream.write_all(resp.as_bytes());
    let _ = stream.flush();
}

fn main() {
    let port = env::var("PORT").unwrap_or_else(|_| "3000".to_string());
    let addr = format!("0.0.0.0:{port}");
    let listener = TcpListener::bind(&addr).expect("Gagal bind TCP listener HazardBot Rust");
    for conn in listener.incoming() {
        if let Ok(stream) = conn {
            thread::spawn(move || handle_client(stream));
        }
    }
}
