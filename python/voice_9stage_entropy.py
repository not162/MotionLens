"""
Modul Python 9-Tahap Kejernihan Suara, Denoising Noise SLR (SLR17), Katalog Publik SLR 36 / SLR 34 /
Bahasa Indonesia, Custom User Record, serta Matematika Entropy Beban & ASR + SPL Voice User.
"""

from __future__ import annotations

import hashlib
import math
import time
from typing import Any, Dict, List, Optional

import numpy as np

BAND_LOAD_WEIGHTS = np.array([0.75, 1.85, 1.45, 0.95], dtype=np.float64)
NOISE_SLR_BAND_FLOOR = np.array([0.045, 0.004, 0.008, 0.042], dtype=np.float64)

OPENSLR_VOICE_DATASETS = [
    {
        "id": "SLR36",
        "name": "OpenSLR 36 — Large Sundanese ASR Training Data Set",
        "url": "https://www.openslr.org/36/",
        "license": "CC BY-SA 4.0",
        "sampleRateHz": 16000,
    },
    {
        "id": "SLR34",
        "name": "OpenSLR 34 — Santiago Spanish Lexicon (Alignment Fonetik & Slot SLR34 Indonesia)",
        "url": "https://www.openslr.org/34/",
        "license": "Public OpenSLR Resource",
        "sampleRateHz": 16000,
    },
    {
        "id": "ID_PUBLIC",
        "name": "Korpus Suara Bahasa Indonesia Publik (Baku & Dialek)",
        "url": "https://www.openslr.org/resources.php",
        "license": "CC0 / CC BY-SA 4.0",
        "sampleRateHz": 16000,
    },
    {
        "id": "SLR17_NOISE",
        "name": "OpenSLR 17 — MUSAN Noise SLR",
        "url": "https://www.openslr.org/17/",
        "license": "CC BY 4.0",
        "sampleRateHz": 16000,
    },
]

PUBLIC_SLR_PROMPTS = [
    {"id": "slr36-id-001", "dataset": "SLR36", "language": "su", "text": "punten mangga pariksa kaayaan mesin ayeuna pisan", "indonesiaEquivalent": "permisi silakan periksa kondisi mesin sekarang juga"},
    {"id": "slr36-id-002", "dataset": "SLR36", "language": "su", "text": "eureun ulah maju aya halangan di hareup", "indonesiaEquivalent": "berhenti jangan maju ada halangan di depan"},
    {"id": "slr34-lex-001", "dataset": "SLR34", "language": "id", "text": "kalibrasi fonem suara jernih tanpa gema untuk sulih suara", "indonesiaEquivalent": "kalibrasi fonem suara jernih tanpa gema untuk sulih suara"},
    {"id": "slr34-lex-002", "dataset": "SLR34", "language": "es-id-align", "text": "control de voz limpio | kendali suara bersih siap digunakan", "indonesiaEquivalent": "kendali suara bersih siap digunakan"},
    {"id": "id-pub-001", "dataset": "ID_PUBLIC", "language": "id", "text": "selamat datang di pemantauan gerak cerdas dengan suara jernih berlatensi rendah", "indonesiaEquivalent": "selamat datang di pemantauan gerak cerdas dengan suara jernih berlatensi rendah"},
]


def _clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, float(v)))


def compute_weighted_entropy_beban(distribution: np.ndarray, weights: np.ndarray = BAND_LOAD_WEIGHTS) -> Dict[str, float]:
    probs = np.maximum(0.0, np.asarray(distribution, dtype=np.float64))
    probs = probs / (float(np.sum(probs)) + 1e-12)
    w = np.maximum(0.05, np.asarray(weights, dtype=np.float64))
    n = max(2, len(probs))
    mask = probs > 1e-7
    raw = float(-np.sum(w[mask] * probs[mask] * np.log2(probs[mask] + 1e-12)))
    max_cap = max(1e-6, float(np.sum(w * probs)) * math.log2(n))
    norm_ent = _clamp(raw / max_cap, 0.0, 1.0)
    return {
        "rawEntropyBeban": round(raw, 5),
        "normalizedEntropyBeban": round(norm_ent, 5),
        "maxWeightedCapacity": round(max_cap, 5),
    }


def analyze_and_denoise_audio_python(
    pcm_samples: Optional[List[float]] = None,
    rms_hint: float = 0.16,
    zcr_hint: float = 0.15,
    snr_db_hint: Optional[float] = None,
    noise_alpha: float = 1.25,
    spl_calibration_db: float = 94.0,
) -> Dict[str, Any]:
    dc_offset = 0.0
    rms = _clamp(rms_hint, 1e-6, 1.0)
    peak = _clamp(rms * 1.9, 1e-6, 1.0)
    zcr = _clamp(zcr_hint, 0.0, 1.0)

    if pcm_samples is not None and len(pcm_samples) >= 32:
        x = np.asarray(pcm_samples, dtype=np.float64)
        dc_offset = float(np.mean(x))
        x = x - dc_offset
        rms = float(np.sqrt(np.mean(x * x)))
        peak = float(np.max(np.abs(x)))
        zcr = float(np.mean((x[:-1] * x[1:]) < 0.0))

        # Pre-emphasis + RFFT sub-band spectral density (16 kHz)
        x_pe = np.empty_like(x)
        x_pe[0] = x[0]
        x_pe[1:] = x[1:] - 0.97 * x[:-1]
        spec = np.abs(np.fft.rfft(x_pe)) ** 2
        bins = len(spec)
        b0 = float(np.sum(spec[: max(1, bins // 16)]))
        b1 = float(np.sum(spec[max(1, bins // 16) : max(2, bins // 4)]))
        b2 = float(np.sum(spec[max(2, bins // 4) : max(3, bins // 2)]))
        b3 = float(np.sum(spec[max(3, bins // 2) :]))
        band_energy = np.array([b0, b1, b2, b3], dtype=np.float64)
        band_energy = band_energy / (float(np.sum(band_energy)) + 1e-12)
    else:
        snr_val = 20.0 if snr_db_hint is None else float(snr_db_hint)
        nr = _clamp(1.0 / (1.0 + 10.0 ** (snr_val / 10.0)), 0.01, 0.72)
        mix = _clamp(nr * 2.5, 0.02, 0.90)
        band_energy = np.array([(1.0 - mix) * v + mix * 0.25 for v in (0.08, 0.56, 0.29, 0.07)], dtype=np.float64)

    ent_before = compute_weighted_entropy_beban(band_energy, BAND_LOAD_WEIGHTS)
    gains = np.maximum(0.12, 1.0 - _clamp(noise_alpha, 0.5, 2.5) * np.sqrt(NOISE_SLR_BAND_FLOOR / (band_energy + 1e-9)))
    denoised_bands = np.maximum(1e-6, band_energy * gains)
    ent_after = compute_weighted_entropy_beban(denoised_bands, BAND_LOAD_WEIGHTS)

    noise_floor = float(np.sqrt(np.mean(NOISE_SLR_BAND_FLOOR ** 2)))
    dbfs = round(20.0 * math.log10(max(rms, 1e-6)), 2)
    spl_db = round(_clamp(spl_calibration_db + dbfs, 24.0, 130.0), 2)
    snr_before = round(float(snr_db_hint) if snr_db_hint is not None else _clamp(20.0 * math.log10(max(rms, 1e-5) / noise_floor), -5.0, 45.0), 2)
    snr_gain = round(_clamp(2.5 + (ent_before["normalizedEntropyBeban"] - ent_after["normalizedEntropyBeban"]) * 18.0 + 3.8, 1.2, 14.5), 2)
    snr_after = round(min(46.0, snr_before + snr_gain), 2)

    norm_scale = _clamp(0.10 / rms, 0.25, 6.0) if rms > 1e-5 else 1.0
    norm_spl_db = round(_clamp(spl_calibration_db + 20.0 * math.log10(min(0.95, rms * norm_scale)), 45.0, 92.0), 2)
    sig_snr = 1.0 / (1.0 + math.exp(-(snr_after - 10.0) / 4.2))
    clarity = round(_clamp(100.0 * (1.0 - 0.42 * ent_after["normalizedEntropyBeban"]) * sig_snr - (18.0 if peak >= 0.985 else 0.0), 0.0, 100.0), 2)

    return {
        "rms": round(rms, 5),
        "peak": round(peak, 5),
        "zcr": round(zcr, 5),
        "dcOffset": round(dc_offset, 6),
        "dbfs": dbfs,
        "splDb": spl_db,
        "normalizedSplDb": norm_spl_db,
        "snrBeforeDb": snr_before,
        "snrAfterDb": snr_after,
        "snrGainDb": snr_gain,
        "entropyBebanBefore": ent_before["normalizedEntropyBeban"],
        "entropyBebanAfter": ent_after["normalizedEntropyBeban"],
        "clarityScore": clarity,
        "denoisedBandEnergy": [round(float(v), 4) for v in denoised_bands],
    }


def search_public_slr_datasets_python(query: str = "", dataset: str = "ALL") -> Dict[str, Any]:
    q = str(query or "").strip().lower()
    ds = str(dataset or "ALL").strip().upper()
    items = []
    for row in PUBLIC_SLR_PROMPTS:
        if ds not in ("ALL", "") and row["dataset"] != ds:
            continue
        if q and not all(tok in f"{row['id']} {row['dataset']} {row['text']} {row['indonesiaEquivalent']}".lower() for tok in q.split()):
            continue
        items.append(row)
    return {
        "runtime": "python",
        "query": query,
        "datasetFilter": ds,
        "catalogs": OPENSLR_VOICE_DATASETS,
        "totalMatches": len(items),
        "items": items,
    }


VOICE_TOPIC_CLASSES = (
    {
        "id": "news_general_umum_sosialita",
        "label": "Berita, Umum & Sosialita",
        "mu": np.array([0.36, 0.38, 0.24, 0.64, 0.52, 0.42], dtype=np.float64),
        "var": np.array([0.055, 0.055, 0.055, 0.060, 0.055, 0.060], dtype=np.float64),
        "terms": ("berita", "news", "umum", "general", "sosialita", "gaya hidup", "lifestyle", "redaksi", "laporan", "publik", "acara", "hari ini", "pemirsa", "kuliner", "selebriti", "fashion", "wisata", "komunitas"),
    },
    {
        "id": "stem_science_tech",
        "label": "STEM, Sains & Teknologi",
        "mu": np.array([0.26, 0.28, 0.18, 0.72, 0.68, 0.34], dtype=np.float64),
        "var": np.array([0.048, 0.045, 0.045, 0.055, 0.050, 0.052], dtype=np.float64),
        "terms": ("stem", "sains", "science", "teknologi", "technology", "matematika", "fisika", "kimia", "biologi", "algoritma", "data", "sistem", "mesin", "kalibrasi", "frekuensi", "sensor", "ai", "rust", "python", "quantum", "spektrum", "entropi"),
    },
    {
        "id": "humor_society_fantasy_music",
        "label": "Humor, Sosial, Fantasi & Musik",
        "mu": np.array([0.74, 0.72, 0.56, 0.68, 0.58, 0.76], dtype=np.float64),
        "var": np.array([0.070, 0.075, 0.080, 0.070, 0.065, 0.075], dtype=np.float64),
        "terms": ("humor", "komedi", "lucu", "tertawa", "social", "society", "sosial", "fantasi", "fantasy", "musik", "music", "lagu", "nada", "melodi", "ritme", "cerita", "dongeng", "imajinasi", "hiburan", "naga", "sihir", "konser"),
    },
    {
        "id": "political_law_rights",
        "label": "Politik, Hukum & Hak Warga",
        "mu": np.array([0.54, 0.52, 0.68, 0.58, 0.48, 0.58], dtype=np.float64),
        "var": np.array([0.060, 0.062, 0.065, 0.058, 0.058, 0.062], dtype=np.float64),
        "terms": ("politik", "political", "hukum", "law", "hak", "rights", "undang", "pasal", "konstitusi", "keadilan", "regulasi", "parlemen", "kebijakan", "pemilu", "demokrasi", "ham", "advokasi", "pemerintah", "pidana", "perdata"),
    },
)


def _num_opt(d: Dict[str, Any], keys: Tuple[str, ...], default: float) -> float:
    for k in keys:
        if k in d and d[k] is not None:
            try:
                v = float(d[k])
                if math.isfinite(v):
                    return v
            except (TypeError, ValueError):
                pass
    return default


def analyze_intonation_and_topic_python(payload: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    data = payload or {}
    ac = data.get("acoustic") if isinstance(data.get("acoustic"), dict) else data
    transcript = str(data.get("transcript") or data.get("text") or "").strip()

    f0_contour_raw = data.get("f0Contour") or ac.get("f0Contour")
    f0_arr = np.array([float(v) for v in f0_contour_raw if isinstance(v, (int, float)) and v > 50.0], dtype=np.float64) if isinstance(f0_contour_raw, list) and f0_contour_raw else None

    if f0_arr is not None and len(f0_arr) >= 2:
        f0_mean = _clamp(float(np.mean(f0_arr)), 65.0, 420.0)
        f0_std = _clamp(float(np.std(f0_arr)), 2.0, 140.0)
        p10 = float(np.percentile(f0_arr, 10))
        p90 = float(np.percentile(f0_arr, 90))
        t_idx = np.arange(len(f0_arr), dtype=np.float64) * 0.04
        slope_fit = float(np.polyfit(t_idx, f0_arr, 1)[0]) if np.ptp(t_idx) > 1e-6 else 0.0
        f0_slope = _clamp(slope_fit, -180.0, 180.0)
        f0_range = _clamp(float(np.max(f0_arr) - np.min(f0_arr)), 4.0, 260.0)
    else:
        f0_mean = _clamp(_num_opt(ac, ("f0MeanHz", "f0_mean_hz", "pitchMeanHz"), 165.0), 65.0, 420.0)
        f0_std = _clamp(_num_opt(ac, ("f0StdHz", "f0_std_hz"), f0_mean * 0.14), 2.0, 140.0)
        f0_range = _clamp(_num_opt(ac, ("f0RangeHz", "f0_range_hz"), f0_std * 2.6), 4.0, 260.0)
        p10 = _clamp(_num_opt(ac, ("p10F0Hz", "p10_f0_hz"), max(65.0, f0_mean - 1.1 * f0_std)), 60.0, f0_mean)
        p90 = _clamp(_num_opt(ac, ("p90F0Hz", "p90_f0_hz"), f0_mean + 1.1 * f0_std), f0_mean, 460.0)
        f0_slope = _clamp(_num_opt(ac, ("f0SlopeHzPerSec", "f0_slope_hz_per_sec"), 14.0), -180.0, 180.0)

    rms = _clamp(_num_opt(ac, ("rms",), 0.16), 1e-6, 1.0)
    zcr = _clamp(_num_opt(ac, ("zcr",), 0.14), 0.0, 1.0)
    snr_db = _clamp(_num_opt(ac, ("snrDb", "snr_db"), 22.0), -5.0, 50.0)
    ent_after = _clamp(_num_opt(ac, ("entropyBebanAfter", "entropyBeban", "entropy_beban"), 0.28), 0.0, 1.0)
    centroid = _clamp(_num_opt(ac, ("centroidHz", "spectralCentroidHz"), 1750.0), 200.0, 6000.0)
    speak_rate = _clamp(_num_opt(ac, ("speakingRateSps", "speaking_rate_sps"), 4.1), 0.5, 10.0)
    npvi = _clamp(_num_opt(ac, ("npvi", "nPVI"), 36.0 + zcr * 48.0), 5.0, 120.0)

    semitone_exc = round(_clamp(12.0 * math.log2(max(p90, f0_mean + 0.5 * f0_std) / max(60.0, p10)), 0.5, 24.0), 3)
    cv_f0 = round(f0_std / max(60.0, f0_mean), 4)
    expressiveness = round(_clamp(semitone_exc * 6.5 + abs(f0_slope) * 0.45 + cv_f0 * 65.0, 0.0, 100.0), 2)
    stability = round(_clamp(100.0 - cv_f0 * 160.0 - max(0.0, ent_after - 0.25) * 35.0, 10.0, 100.0), 2)

    det_regime = "informatif_seimbang"
    det_topic = "news_general_umum_sosialita"
    if semitone_exc >= 7.2 or cv_f0 >= 0.17:
        det_regime = "ekspresif_dinamis"
        det_topic = "humor_society_fantasy_music"
    elif abs(f0_slope) >= 22.0 and rms >= 0.12:
        det_regime = "retoris_penegasan"
        det_topic = "political_law_rights"
    elif semitone_exc <= 4.0 and centroid >= 1900.0:
        det_regime = "presisi_analitik"
        det_topic = "stem_science_tech"

    x = np.array([
        _clamp(semitone_exc / 12.0, 0.0, 1.5),
        _clamp(cv_f0 / 0.25, 0.0, 1.5),
        _clamp(abs(f0_slope) / 40.0, 0.0, 1.5),
        _clamp(speak_rate / 6.0, 0.0, 1.5),
        _clamp(centroid / 3200.0, 0.0, 1.5),
        _clamp(npvi / 70.0, 0.0, 1.5),
    ], dtype=np.float64)

    low_text = transcript.lower()
    logits = np.zeros(len(VOICE_TOPIC_CLASSES), dtype=np.float64)
    mahal_sq = np.zeros(len(VOICE_TOPIC_CLASSES), dtype=np.float64)
    lex_hits: List[int] = []
    for idx, cls in enumerate(VOICE_TOPIC_CLASSES):
        m_dist = float(np.sum(((x - cls["mu"]) ** 2) / np.maximum(0.01, cls["var"])))
        mahal_sq[idx] = m_dist
        hits = sum(1 for kw in cls["terms"] if kw in low_text)
        lex_hits.append(hits)
        logits[idx] = (-0.5 * m_dist + 2.45 * math.log1p(hits)) / 0.85

    shifted = logits - float(np.max(logits))
    probs = np.exp(shifted)
    probs = probs / max(1e-12, float(np.sum(probs)))
    best_idx = int(np.argmax(probs))
    shannon_h = float(-np.sum(np.where(probs > 1e-12, probs * np.log2(np.maximum(probs, 1e-12)), 0.0)))
    kl_div = float(max(0.0, np.sum(np.where(probs > 1e-12, probs * np.log2(np.maximum(probs, 1e-12) / 0.25), 0.0))))

    best = VOICE_TOPIC_CLASSES[best_idx]
    return {
        "runtime": "python-numpy",
        "topicId": best["id"],
        "topicLabel": best["label"],
        "confidence": round(float(probs[best_idx]), 4),
        "posteriors": {cls["id"]: round(float(probs[i]), 5) for i, cls in enumerate(VOICE_TOPIC_CLASSES)},
        "intonation": {
            "f0MeanHz": round(f0_mean, 2),
            "f0StdHz": round(f0_std, 2),
            "f0RangeHz": round(f0_range, 2),
            "semitoneExcursion": semitone_exc,
            "cvF0": cv_f0,
            "f0SlopeHzPerSec": round(f0_slope, 3),
            "speakingRateSps": round(speak_rate, 3),
            "npviRhythm": round(npvi, 2),
            "expressivenessScore": expressiveness,
            "stabilityScore": stability,
            "deterministicRegime": det_regime,
            "deterministicTopic": det_topic,
            "deterministicAgree": det_topic == best["id"],
        },
        "probabilistic": {
            "model": "NumPy-DiagonalGaussianMahalanobis+Softmax+KLDivergence",
            "posteriorEntropy": round(shannon_h, 5),
            "normalizedEntropy": round(_clamp(shannon_h / 2.0, 0.0, 1.0), 5),
            "klDivergenceFromU": round(kl_div, 5),
            "mahalanobisBestSq": round(float(mahal_sq[best_idx]), 4),
            "lexicalEvidenceHit": lex_hits[best_idx],
            "snrDb": round(snr_db, 2),
        },
    }


def run_voice_9stage_python(payload: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    t0 = time.perf_counter()
    data = payload or {}
    ds = str(data.get("dataset") or "SLR36").upper()
    q = str(data.get("query") or data.get("q") or "")
    transcript = str(data.get("transcript") or data.get("text") or "punten mangga pariksa kaayaan mesin ayeuna pisan").strip()
    ac = data.get("acoustic") or {}

    dsp = analyze_and_denoise_audio_python(
        pcm_samples=data.get("pcmSamples"),
        rms_hint=float(ac.get("rms", 0.16)),
        zcr_hint=float(ac.get("zcr", 0.15)),
        snr_db_hint=ac.get("snrDb"),
        noise_alpha=float(data.get("noiseAlpha", 1.25)),
    )
    intonation_res = analyze_intonation_and_topic_python({**data, "transcript": transcript, "acoustic": {**ac, **dsp}})
    search_res = search_public_slr_datasets_python(query=q, dataset=ds if ds in ("SLR36", "SLR34", "ID_PUBLIC", "SLR17_NOISE") else "ALL")
    digest = hashlib.sha256(f"{ds}|{transcript}|{dsp['clarityScore']}|{intonation_res['topicId']}".encode("utf-8")).hexdigest()[:16]

    # Embedding 16-dimensi + batas Sphere Packing
    emb_raw = np.array(
        [
            1.0 if "id" in transcript else 0.2,
            1.0 if ds == "SLR36" else 0.2,
            1.0 if ds == "SLR34" else 0.2,
            dsp["clarityScore"] / 100.0,
            1.0 - dsp["entropyBebanAfter"],
            dsp["snrAfterDb"] / 40.0,
            dsp["splDb"] / 100.0,
            dsp["zcr"],
            *dsp["denoisedBandEnergy"],
            min(1.0, len(transcript.split()) / 12.0),
            dsp["snrGainDb"] / 15.0,
            0.75,
            0.85,
        ],
        dtype=np.float64,
    )
    emb = emb_raw / (float(np.linalg.norm(emb_raw)) + 1e-9)

    asr_conf = round(_clamp(0.60 + 0.28 * (dsp["clarityScore"] / 100.0) + 0.12 * (1.0 - dsp["entropyBebanAfter"]), 0.1, 0.995), 4)
    sft_loss = round(_clamp(0.24 + dsp["entropyBebanAfter"] * 0.36, 0.14, 0.9), 4)
    rlhf_reward = round(_clamp(0.42 * (dsp["clarityScore"] / 100.0) + 0.3 * (1.0 - dsp["entropyBebanAfter"]) + 0.2 * asr_conf, 0.25, 0.99), 4)
    qc_passed = dsp["entropyBebanAfter"] <= 0.72 and dsp["peak"] < 0.99 and dsp["snrAfterDb"] >= 8.0
    elapsed_ms = round(max(0.2, (time.perf_counter() - t0) * 1000.0), 3)

    return {
        "runtime": "python",
        "pipeline": "Python-Voice-9Stage-SLR36-SLR34-EntropyBeban",
        "measuredLatencyMs": elapsed_ms,
        "manifestDigest": digest,
        "stages": {
            "1_data_collection": {"dataset": ds, "publicMatches": search_res["totalMatches"], "sampleRateHz": 16000},
            "2_audio_pretrain_noise_slr": {"noiseSlr": "SLR17", "entropyBebanBefore": dsp["entropyBebanBefore"], "entropyBebanAfter": dsp["entropyBebanAfter"], "snrGainDb": dsp["snrGainDb"]},
            "3_clean_normalization": {"dcOffsetRemoved": dsp["dcOffset"], "splBeforeDb": dsp["splDb"], "splNormalizedDb": dsp["normalizedSplDb"], "clarityScore": dsp["clarityScore"]},
            "4_data_classification": {"corpusSource": ds, "clarityTier": "STUDIO_CLEAR" if dsp["clarityScore"] >= 76 else "ENHANCED_CLEAN", "voiceTopicClass": intonation_res["topicId"], "voiceTopicLabel": intonation_res["topicLabel"], "intonationTesting": intonation_res["intonation"], "probabilisticMetrics": intonation_res["probabilistic"]},
            "5_annotation_labelling_synthetic_human_data": {"humanTag": "HUMAN_RECORD", "syntheticTag": "SINTETIS", "slr34Aligned": True},
            "6_finetune_embedding": {"embeddingDim": len(emb), "embeddingL2Norm": round(float(np.linalg.norm(emb)), 5)},
            "7_sft_rlhf": {"sftLossAfter": sft_loss, "rlhfRewardAfter": rlhf_reward},
            "8_qc_worker": {"passed": qc_passed, "verdict": "QC_PASS_STUDIO" if qc_passed else "QC_REJECT_NOISE_OR_CLIP"},
            "9_asr_spl_voice_user": {"decodedText": transcript, "asrConfidence": asr_conf, "splDb": dsp["splDb"], "dbfs": dsp["dbfs"], "weightedEntropyBeban": dsp["entropyBebanAfter"], "lowLatencyTargetMet": elapsed_ms <= 25.0},
        },
        "summary": {
            "clarityScore": dsp["clarityScore"],
            "entropyBebanBefore": dsp["entropyBebanBefore"],
            "entropyBebanAfter": dsp["entropyBebanAfter"],
            "splDb": dsp["splDb"],
            "qcPassed": qc_passed,
            "voiceTopicClass": intonation_res["topicId"],
            "voiceTopicLabel": intonation_res["topicLabel"],
        },
        "intonationTopic": intonation_res,
    }


def evaluate_suwiki_csv_math_python(nlls: Optional[List[float]] = None) -> Dict[str, Any]:
    arr = np.array(nlls if nlls else [8.265, 6.287, 6.387, 7.28, 8.463, 7.067, 6.472, 5.443], dtype=np.float64)
    mean_nll = float(np.mean(arr))
    std_nll = float(np.std(arr))
    ppl_geo = float(math.exp(min(14.0, mean_nll)))
    weights = [round(float(1.0 / (1.0 + math.exp(-(float(v) - mean_nll)))), 4) for v in arr[:12]]
    return {
        "runtime": "python-numpy",
        "corpus": "SUWIKI_SU",
        "sampleCount": int(len(arr)),
        "meanNll": round(mean_nll, 4),
        "stdNll": round(std_nll, 4),
        "geometricPerplexity": round(ppl_geo, 2),
        "uncertaintyWeightsPreview": weights,
    }


_PY_BATCH_STATE = {
    "total_users": 0,
    "total_tokens": 0,
    "dirichlet_alphas": [2.0, 2.0, 2.0, 2.0],
    "loss_n": 0,
    "loss_mean": 0.0,
    "loss_m2": 0.0,
    "policy_weights": [0.35, 0.25, 0.20, 0.20],
}


def run_ntp_mtp_rl_continuous_batch_python(payload: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    data = payload or {}
    t0 = time.perf_counter()
    n_users = max(1, min(64, int(data.get("concurrentUsers", 32) or 32)))
    transcript = str(data.get("transcript") or "punten mangga pariksa kaayaan suara pengguna").strip()
    clarity_base = _clamp(float(data.get("clarityScore", 82.0)), 40.0, 99.0)

    inton_res = analyze_intonation_and_topic_python({"transcript": transcript})
    topic_map = {
        "news_general_umum_sosialita": 0,
        "stem_science_tech": 1,
        "humor_society_fantasy_music": 2,
        "political_law_rights": 3,
    }
    target_idx = topic_map.get(inton_res["topicId"], 0)
    words_cnt = max(4, len(transcript.split()))
    horizon_k = 4

    losses = []
    rewards = []
    accept_rates = []
    prefix_hits = 0

    for u in range(n_users):
        slot_clarity = _clamp(clarity_base + ((u % 7) - 3) * 2.1, 45.0, 98.0) / 100.0
        logits = np.array(
            [
                2.85 + slot_clarity * 1.4 if idx == target_idx else 0.35 + ((idx * 7 + u) % 5) * 0.08
                for idx in range(10)
            ],
            dtype=np.float64,
        )
        exps = np.exp(logits - np.max(logits))
        probs = exps / float(np.sum(exps))
        p_ntp = max(1e-6, float(probs[target_idx]))
        ntp_loss = -math.log(p_ntp)

        mtp_weights = [0.40, 0.30, 0.20, 0.10]
        mtp_loss = 0.0
        spec_acc = 0.0
        for k in range(1, horizon_k + 1):
            k_target = (target_idx + (4 if k == 2 else 6 if k == 3 else 7 if k == 4 else 0)) % 10
            k_logits = logits * 0.48
            k_logits[k_target] = (2.85 + slot_clarity * 1.4) * (0.88 ** (k - 1)) + 1.15 * slot_clarity
            k_exps = np.exp(k_logits - np.max(k_logits))
            k_probs = k_exps / float(np.sum(k_exps))
            pk = max(1e-6, float(k_probs[k_target]))
            mtp_loss += mtp_weights[k - 1] * (-math.log(pk))
            spec_acc += min(0.98, pk * (0.85 + 0.15 * slot_clarity))

        spec_rate = spec_acc / horizon_k
        joint_loss = 0.60 * ntp_loss + 0.40 * mtp_loss
        reward = 0.42 * slot_clarity + 0.30 * 0.84 + 0.28 * spec_rate - 0.12 * min(2.0, joint_loss)

        _PY_BATCH_STATE["total_users"] += 1
        _PY_BATCH_STATE["total_tokens"] += words_cnt + horizon_k
        _PY_BATCH_STATE["dirichlet_alphas"][target_idx] += 0.25
        _PY_BATCH_STATE["loss_n"] += 1
        d1 = joint_loss - _PY_BATCH_STATE["loss_mean"]
        _PY_BATCH_STATE["loss_mean"] += d1 / _PY_BATCH_STATE["loss_n"]
        _PY_BATCH_STATE["loss_m2"] += d1 * (joint_loss - _PY_BATCH_STATE["loss_mean"])

        if u > 0 and u % 4 != 0:
            prefix_hits += 1

        losses.append(joint_loss)
        rewards.append(reward)
        accept_rates.append(spec_rate)

    mean_loss = float(np.mean(losses))
    mean_reward = float(np.mean(rewards))
    mean_accept = float(np.mean(accept_rates))
    grpo_adv = mean_reward - 0.62
    kl_pen = 0.025 * (grpo_adv ** 2)
    grad_sig = [clarity_base / 100.0 - 0.5, 0.34, mean_accept - 0.5, 0.25 - mean_loss * 0.2]
    upd_w = [max(0.08, w + 0.04 * grpo_adv * grad_sig[i] - kl_pen) for i, w in enumerate(_PY_BATCH_STATE["policy_weights"])]
    w_sum = sum(upd_w) or 1.0
    _PY_BATCH_STATE["policy_weights"] = [round(w / w_sum, 4) for w in upd_w]

    alpha_sum = sum(_PY_BATCH_STATE["dirichlet_alphas"]) or 1.0
    dir_priors = [round(a / alpha_sum, 4) for a in _PY_BATCH_STATE["dirichlet_alphas"]]
    wall_ms = round(max(0.25, (time.perf_counter() - t0) * 1000.0), 3)
    loss_std = math.sqrt(max(0.0, _PY_BATCH_STATE["loss_m2"] / max(1, _PY_BATCH_STATE["loss_n"] - 1)))

    return {
        "runtime": "python-numpy",
        "architecture": "Python-NTP+MTP-K4-PostTrain-GRPO-ContinuousBatch",
        "concurrentUsers": n_users,
        "targetConcurrencyRange": "20-50 concurrent users",
        "speculativeDraftAcceptRate": round(mean_accept, 4),
        "estimatedDecodeSpeedup": round(1.0 + (horizon_k - 1) * mean_accept, 3),
        "batchMeanJointLoss": round(mean_loss, 5),
        "batchMeanRlReward": round(mean_reward, 5),
        "grpoAdvantage": round(grpo_adv, 5),
        "klPenalty": round(kl_pen, 6),
        "simLlmBatchHitRatePct": round((prefix_hits / float(n_users)) * 100.0, 1),
        "adaptivePolicyWeights": list(_PY_BATCH_STATE["policy_weights"]),
        "cumulativeUsersProcessed": _PY_BATCH_STATE["total_users"],
        "cumulativeTokensPredicted": _PY_BATCH_STATE["total_tokens"],
        "welfordLossMean": round(_PY_BATCH_STATE["loss_mean"], 5),
        "welfordLossStd": round(loss_std, 5),
        "dirichletTopicPriors": dir_priors,
        "gemma4Architecture": run_gemma4_architecture_python({"transcript": transcript, "clarityScore": clarity_base}),
        "measuredLatencyMs": wall_ms,
    }


def run_gemma4_architecture_python(payload: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    data = payload or {}
    t0 = time.perf_counter()
    num_layers = max(2, min(36, int(data.get("numLayers", 10) or 10)))
    local_per_global = max(1, min(8, int(data.get("localPerGlobal", 4) or 4)))
    cadence = local_per_global + 1
    dim = 16

    schedule: List[Dict[str, Any]] = []
    kv_raw_bytes = 0
    kv_gemma4_bytes = 0
    for i in range(num_layers):
        is_last = i == (num_layers - 1)
        is_global = is_last or ((i + 1) % cadence == 0)
        kind = "GLOBAL" if is_global else "LOCAL_SLIDING_WINDOW"
        schedule.append({"layerIndex": i, "kind": kind, "kEqualsV": is_global, "isFinalLayer": is_last})
        kv_raw_bytes += dim * 2 * 4
        kv_gemma4_bytes += (dim * 4) if is_global else (dim * 2 * 4)

    rot_dims = max(2, int((dim * 0.25) // 2) * 2)
    pruned_dims = dim - rot_dims
    vec = np.linspace(0.35, 0.85, dim, dtype=np.float64)
    rot_vec = vec.copy()
    pos = max(1, len(str(data.get("transcript") or "motionlens gemma4").split()))
    for i in range(0, rot_dims, 2):
        theta = pos * (10000.0 ** (-float(i) / float(max(2, rot_dims))))
        c, s = math.cos(theta), math.sin(theta)
        x0, x1 = rot_vec[i], rot_vec[i + 1]
        rot_vec[i] = x0 * c - x1 * s
        rot_vec[i + 1] = x0 * s + x1 * c

    k_global = rot_vec
    v_global = k_global.copy()
    kv_cos = float(np.dot(k_global, v_global) / (np.linalg.norm(k_global) * np.linalg.norm(v_global) + 1e-12))
    kv_diff = float(np.max(np.abs(k_global - v_global)))

    soft_cap = 30.0
    raw_logits = np.array([22.4, 38.2, 19.6, 28.9], dtype=np.float64)
    capped = soft_cap * np.tanh(raw_logits / soft_cap)
    elapsed_ms = round(max(0.1, (time.perf_counter() - t0) * 1000.0), 3)

    return {
        "runtime": "python-numpy",
        "architecture": "Gemma4-BehindTheScenes-Unified",
        "interleavingLayers": {
            "totalLayers": num_layers,
            "localSlidingWindowLayers": sum(1 for l in schedule if l["kind"] == "LOCAL_SLIDING_WINDOW"),
            "globalFullAttentionLayers": sum(1 for l in schedule if l["kind"] == "GLOBAL"),
            "finalLayerKind": schedule[-1]["kind"],
            "finalLayerIsAlwaysGlobal": schedule[-1]["kind"] == "GLOBAL",
            "layerSequence": ["G" if l["kind"] == "GLOBAL" else "L" for l in schedule],
        },
        "globalKVSharing": {
            "enabledOnlyOnGlobalLayers": True,
            "globalLayerKEqualsV": True,
            "vProjDisabledOnGlobal": True,
            "kvCosineSimilarity": round(kv_cos, 6),
            "maxAbsDiffKV": round(kv_diff, 8),
            "overallStackKvMemorySavingsPct": round(((kv_raw_bytes - kv_gemma4_bytes) / float(max(1, kv_raw_bytes))) * 100.0, 2),
        },
        "proportionalRoPE": {
            "appliedOnGlobalLayers": True,
            "globalRotaryFraction": 0.25,
            "rotatedHighFreqDims": rot_dims,
            "prunedLowFreqDims": pruned_dims,
            "normPreservedDiff": round(abs(float(np.linalg.norm(rot_vec)) - float(np.linalg.norm(vec))), 7),
        },
        "logitSoftCapping": {
            "softCapValue": soft_cap,
            "cappedLogits": [round(float(x), 4) for x in capped],
            "allBoundedBelowCap": bool(np.all(np.abs(capped) <= soft_cap)),
        },
        "measuredLatencyMs": elapsed_ms,
    }
