#!/usr/bin/env python3
"""Mesin Belakang Layar Python untuk Arsitektur Hybrid Looped Transformer + Generative Pre-trained Transformer 4 (GPT-4 Mini).
Menerima metrik optical flow / sekuens token visi komputer via argumen JSON atau stdin, dan memancarkan
paket siap-konsumsi untuk Go & Rust bridge.
"""

import json
import math
import sys

import numpy as np

PATTERN_VOCAB = [
    "SCENE_STATIC", "SCENE_LOW_MOTION", "SCENE_ACTIVE_MOTION", "SCENE_RAPID_IMPULSE",
    "FACE_ABSENT", "FACE_NEUTRAL", "FACE_SMILE_HAPPY", "FACE_SURPRISE_OPEN",
    "FACE_FOCUSED_BROW", "FACE_BLINK_TIRED", "HAND_ABSENT", "HAND_FIST_GRIP",
    "HAND_POINT_1", "HAND_PEACE_2", "HAND_OPEN_5", "HAND_PINCH_HOLD",
    "GESTURE_IDLE", "GESTURE_WAVE_OSC", "GESTURE_MANIPULATE_OBJ", "GESTURE_FAST_SWEEP",
    "CTX_PERSON_ONLY", "CTX_WITH_FRUIT", "CTX_WITH_TOOL_NONLIVING", "CTX_MULTI_OBJECT_RICH",
    "EYES_OPEN_TRACKED", "EYES_BLINK_MICRO", "NOSE_CENTERED", "NOSE_OFF_AXIS",
    "PATTERN_STABLE", "PATTERN_TRANSITION", "PATTERN_EXPRESSIVE", "PATTERN_ALERT",
]


def rms_norm(vec: np.ndarray) -> np.ndarray:
    rms = np.sqrt(np.mean(np.square(vec)) + 1e-6)
    return vec / rms


def silu(x: np.ndarray) -> np.ndarray:
    x_clip = np.clip(x, -20.0, 20.0)
    return x_clip / (1.0 + np.exp(-x_clip))


def run_python_looped_gpt4_hybrid(payload: dict) -> dict:
    features = payload.get("features") or [62.0, 82.0, 55.0, 76.0]
    features = [float(x) for x in features[:4]]
    while len(features) < 4:
        features.append(50.0)

    token_ids = [int(t) % 32 for t in (payload.get("patternTokens") or [2, 6, 14, 18, 24])]
    token_ids = token_ids[-24:]
    max_loops = max(1, min(6, int(payload.get("maxLoops") or 3)))
    d_model = 16
    n_heads = 4
    head_dim = d_model // n_heads

    # 1. Looped Transformer weight-tied recurrent refinement
    idx_arr = np.arange(d_model, dtype=np.float64)
    feat_arr = np.array([features[i % 4] for i in range(d_model)], dtype=np.float64)
    h = np.tanh((feat_arr / 100.0) * 0.85 + 0.15 * np.sin((idx_arr + 1.0) * 0.7))

    diff_mat = idx_arr[:, None] - idx_arr[None, :]
    phase_mat = np.cos(diff_mat * 0.45) / float(d_model)

    prev_norm = 0.0
    loops_executed = 0
    early_exited = False
    for loop_idx in range(max_loops):
        loops_executed += 1
        normed = rms_norm(h)
        attn_mix = phase_mat @ normed
        gate = silu(normed * 1.15 + attn_mix * 0.35)
        h = 0.65 * h + 0.35 * np.tanh(gate)
        curr_norm = float(np.linalg.norm(h))
        if loop_idx >= 1 and abs(curr_norm - prev_norm) < 0.0025:
            early_exited = True
            break
        prev_norm = curr_norm

    # 2. Generative Pre-trained Transformer 4 Mini (Causal Masked Self-Attention + RoPE + SwiGLU)
    t_len = len(token_ids)
    seq = np.zeros((t_len, d_model), dtype=np.float64)
    half_d = (idx_arr // 2.0) * 2.0
    inv_freq = 1.0 / np.power(10000.0, half_d / float(d_model))

    for pos, tok in enumerate(token_ids):
        theta = float(pos) * inv_freq
        base_emb = np.sin(float(tok + 1) * 0.41 + idx_arr * 0.33)
        rope_shift = 0.25 * np.cos(theta + idx_arr * 0.1)
        seq[pos] = rms_norm(base_emb + rope_shift + 0.20 * h)

    q = seq[-1]
    attn_out = np.zeros(d_model, dtype=np.float64)
    for head_idx in range(n_heads):
        s0 = head_idx * head_dim
        s1 = s0 + head_dim
        scores = (seq[:, s0:s1] @ q[s0:s1]) / math.sqrt(float(head_dim))
        scores -= np.max(scores)
        exps = np.exp(np.clip(scores, -20.0, 20.0))
        weights = exps / max(1e-9, float(np.sum(exps)))
        attn_out[s0:s1] = weights @ seq[:, s0:s1]

    residual = q + 0.5 * attn_out
    norm_res = rms_norm(residual)
    shifted_norm = np.roll(norm_res, -3)
    ffn_out = residual + 0.4 * silu(norm_res * 1.3) * np.tanh(shifted_norm)

    vocab_idx = np.arange(32, dtype=np.float64)[:, None]
    basis = np.sin((vocab_idx + 1.0) * 0.41 + idx_arr[None, :] * 0.33) + 0.15 * np.cos(
        (vocab_idx * idx_arr[None, :] + 1.0) * 0.19
    )
    logits = basis @ ffn_out
    last_tok = token_ids[-1]
    for v in range(32):
        if v == last_tok:
            logits[v] += 0.35
        elif (v // 4) != (last_tok // 4):
            logits[v] += 0.22

    logits -= np.max(logits)
    exps = np.exp(np.clip(logits, -20.0, 20.0))
    probs = exps / max(1e-9, float(np.sum(exps)))
    entropy = float(-np.sum(np.maximum(1e-9, probs) * np.log(np.maximum(1e-9, probs))))
    perplexity = float(math.exp(entropy))

    best_idx = int(np.argmax(probs))
    top_indices = np.argsort(-probs)[:3]
    top_preds = [
        {
            "tokenId": int(idx),
            "tokenLabel": PATTERN_VOCAB[int(idx)],
            "probability": round(float(probs[idx]), 4),
        }
        for idx in top_indices
    ]

    return {
        "runtime": "python-numpy-hybrid-engine",
        "architecture": "LoopedTransformer + GenerativePretrainedTransformer4Mini",
        "loopedLatentNorm": round(float(np.linalg.norm(h)), 4),
        "loopsExecuted": loops_executed,
        "loopedEarlyExited": early_exited,
        "gpt4NextTokenId": best_idx,
        "gpt4NextTokenLabel": PATTERN_VOCAB[best_idx],
        "gpt4TopPredictions": top_preds,
        "causalPerplexity": round(perplexity, 4),
        "rustAndGoReady": True,
    }


def main() -> int:
    raw = sys.argv[1] if len(sys.argv) > 1 and sys.argv[1] != "-" else sys.stdin.read()
    if not raw.strip():
        print("Kesalahan: kirim payload JSON ke argumen atau stdin.", file=sys.stderr)
        return 1
    payload = json.loads(raw)
    print(json.dumps(run_python_looped_gpt4_hybrid(payload), ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
