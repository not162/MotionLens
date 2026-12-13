// Modul Go (Golang) Belakang Layar MotionLens & HazardBot
// Peran khusus Golang:
//   1. Pengendali Latency (adaptive timeout budget, backoff & konkurensi ringan)
//   2. Manajemen Retensi (sliding window token & ring buffer TTL berkapasitas tetap)
//   3. Garbage Collector (runtime.GC, pemangkasan konteks AI & eviksi entri kedaluwarsa saat degradasi token)
//   4. Handler Degradasi Token AI & Deterministic Fallback (NOMINAL -> CONSERVE -> DEGRADED_FALLBACK)
//   5. Bridge Antar Data (normalisasi & digest lintas Python OpenCV/NumPy <-> Rust <-> CV Web <-> Groq AI)
package main

import (
	"encoding/json"
	"flag"
	"fmt"
	"hash/fnv"
	"io"
	"math"
	"os"
	"runtime"
	"strings"
	"sync"
	"time"
)

type BridgeRequest struct {
	Mode                        string             `json:"mode"`
	Features                    []float64          `json:"features"`
	PythonFlow                  map[string]float64 `json:"pythonFlow,omitempty"`
	RustScores                  map[string]float64 `json:"rustScores,omitempty"`
	Classes                     []string           `json:"classes,omitempty"`
	TimelineLen                 int                `json:"timelineLen,omitempty"`
	RawPayloadChars             int                `json:"rawPayloadChars,omitempty"`
	WindowTokensUsed            int                `json:"windowTokensUsed"`
	WindowBudgetTokens          int                `json:"windowBudgetTokens"`
	RequestedCompletionTokens   int                `json:"requestedCompletionTokens"`
	Recent429Count              int                `json:"recent429Count"`
	UpstreamStatus              int                `json:"upstreamStatus"`
	RetainedEntries             int                `json:"retainedEntries"`
	ExpiredEntries              int                `json:"expiredEntries"`
	MaxRetainedEntries          int                `json:"maxRetainedEntries"`
	RetentionWindowSec          int                `json:"retentionWindowSec"`
	ForceGC                     bool               `json:"forceGc"`
	Gpt4NextPattern             string             `json:"gpt4NextPattern,omitempty"`
	VerifiedScore               float64            `json:"verifiedScore,omitempty"`
	RustDigest                  string             `json:"rustDigest,omitempty"`
	GesturePattern              string             `json:"gesturePattern,omitempty"`
	FaceExpression              string             `json:"faceExpression,omitempty"`
	HandPosture                 string             `json:"handPosture,omitempty"`
}

type LatencyControl struct {
	BridgeLatencyMs      float64 `json:"bridgeLatencyMs"`
	RecommendedTimeoutMs int     `json:"recommendedTimeoutMs"`
	RetryAfterMs         int     `json:"retryAfterMs"`
	ConcurrencyWorkers   int     `json:"concurrencyWorkers"`
}

type RetentionPolicy struct {
	RetentionWindowSec int     `json:"retentionWindowSec"`
	MaxRetainedEntries int     `json:"maxRetainedEntries"`
	RetainedAfterGC    int     `json:"retainedAfterGc"`
	WindowTokensUsed   int     `json:"windowTokensUsed"`
	WindowBudgetTokens int     `json:"windowBudgetTokens"`
	UtilizationPct     float64 `json:"utilizationPct"`
}

type GarbageCollectorStats struct {
	GCTriggered          bool   `json:"gcTriggered"`
	TriggerReason        string `json:"triggerReason"`
	EvictedEntries       int    `json:"evictedEntries"`
	CompactedContextChars int   `json:"compactedContextChars"`
	NumGC                uint32 `json:"numGc"`
	HeapAllocBytes       uint64 `json:"heapAllocBytes"`
	HeapReleasedBytes    uint64 `json:"heapReleasedBytes"`
}

type TokenDegradationState struct {
	Tier                        string `json:"tier"`
	Degraded                    bool   `json:"degraded"`
	RecommendedMaxCompletion    int    `json:"recommendedMaxCompletionTokens"`
	RecommendedReasoningEffort  string `json:"recommendedReasoningEffort"`
	RecommendedPayloadCharLimit int    `json:"recommendedPayloadCharLimit"`
	AllowToolCalls              bool   `json:"allowToolCalls"`
	ShouldServeFallback         bool   `json:"shouldServeFallback"`
	Reason                      string `json:"reason"`
}

type InterDataBridge struct {
	BridgeVerified    bool               `json:"bridgeVerified"`
	ConnectedRuntimes []string           `json:"connectedRuntimes"`
	NormalizedUnits   map[string]string  `json:"normalizedUnits"`
	BridgedScore      float64            `json:"bridgedScore"`
	BridgedMetrics    map[string]float64 `json:"bridgedMetrics"`
	InterBridgeDigest string             `json:"interBridgeDigest"`
}

type FallbackState struct {
	Active           bool   `json:"active"`
	Provider         string `json:"provider"`
	FallbackSummary  string `json:"fallbackSummary,omitempty"`
}

type BridgeResponse struct {
	BridgeProtocol   string                `json:"bridgeProtocol"`
	Runtime          string                `json:"runtime"`
	Role             string                `json:"role"`
	Latency          LatencyControl        `json:"latency"`
	Retention        RetentionPolicy       `json:"retention"`
	GarbageCollector GarbageCollectorStats `json:"garbageCollector"`
	TokenDegradation TokenDegradationState `json:"tokenDegradation"`
	InterDataBridge  InterDataBridge       `json:"interDataBridge"`
	Fallback         FallbackState         `json:"fallback"`
}

func clampF(v, lo, hi float64) float64 {
	if v < lo {
		return lo
	}
	if v > hi {
		return hi
	}
	return v
}

func roundDp(v float64, dp int) float64 {
	p := math.Pow(10, float64(dp))
	return math.Round(v*p) / p
}

func computeBridgeDigest(score float64, features []float64, rustDigest, pattern string) string {
	h := fnv.New32a()
	_, _ = fmt.Fprintf(h, "%.2f|", score)
	for _, f := range features {
		_, _ = fmt.Fprintf(h, "%.2f,", f)
	}
	_, _ = fmt.Fprintf(h, "|%s|%s", rustDigest, pattern)
	return fmt.Sprintf("go-fnv1a-%08x", h.Sum32())
}

func buildFallbackIndonesianSummary(score float64, f []float64, req BridgeRequest, tier string) string {
	classesText := "belum tercatat"
	if len(req.Classes) > 0 {
		limit := len(req.Classes)
		if limit > 8 {
			limit = 8
		}
		classesText = strings.Join(req.Classes[:limit], ", ")
	}
	gesture := req.GesturePattern
	if gesture == "" {
		gesture = "Statis / Fokus Diam"
	}
	expr := req.FaceExpression
	if expr == "" {
		expr = "Netral / Tidak Terdeteksi"
	}
	posture := req.HandPosture
	if posture == "" {
		posture = "Tidak Aktif"
	}
	nextPattern := req.Gpt4NextPattern
	if nextPattern == "" {
		nextPattern = "PATTERN_STABLE"
	}
	return fmt.Sprintf(
		"## Ringkasan Fallback Deterministik (Golang Bridge · Mode %s)\n\n"+
			"- **Skor Tervalidasi (Python–Rust Bridge):** %.2f/100\n"+
			"- **Metrik Fitur:** Aktivitas %.1f | Kehalusan %.1f | Variasi Objek %.1f | Aktivitas Tangan %.1f\n"+
			"- **Objek & Konteks:** %s\n"+
			"- **Multimodal (Wajah/Tangan/Pola):** Mimik `%s`, Postur `%s`, Pola `%s`, Prediksi Berikutnya `%s`\n\n"+
			"## Saran Ringkas\n"+
			"1. Pertahankan pencahayaan merata agar deteksi wajah, 5 jari, dan objek kecil tetap stabil.\n"+
			"2. Lakukan gerakan tangan bertahap untuk menjaga keseimbangan skor kehalusan dan aktivitas.\n"+
			"3. Sistem mengaktifkan proteksi retensi & garbage collector Golang otomatis selama degradasi kuota token AI.",
		tier, score, f[0], f[1], f[2], f[3], classesText, expr, posture, gesture, nextPattern,
	)
}

func evaluateResilienceBridge(req BridgeRequest) BridgeResponse {
	start := time.Now()

	features := make([]float64, 4)
	defaults := []float64{62, 82, 55, 76}
	for i := 0; i < 4; i++ {
		if i < len(req.Features) {
			features[i] = clampF(req.Features[i], 0, 100)
		} else {
			features[i] = defaults[i]
		}
	}

	windowSec := req.RetentionWindowSec
	if windowSec <= 0 {
		windowSec = 60
	}
	maxEntries := req.MaxRetainedEntries
	if maxEntries <= 0 {
		maxEntries = 48
	}
	budget := req.WindowBudgetTokens
	if budget <= 0 {
		budget = 5500
	}
	reqComp := req.RequestedCompletionTokens
	if reqComp <= 0 {
		reqComp = 900
	}

	var wg sync.WaitGroup
	var interBridge InterDataBridge
	var deg TokenDegradationState
	var gcStats GarbageCollectorStats
	var ret RetentionPolicy
	var fallback FallbackState

	// Pekerja 1: Bridge Antar Data (Python OpenCV/NumPy <-> Rust Kernel <-> CV Web <-> AI)
	wg.Add(1)
	go func() {
		defer wg.Done()
		pyAct := features[0]
		if v, ok := req.PythonFlow["activity"]; ok {
			pyAct = clampF(v, 0, 100)
		}
		rustScore := req.VerifiedScore
		if rustScore <= 0 {
			if v, ok := req.RustScores["verifiedScore"]; ok && v > 0 {
				rustScore = v
			} else {
				rustScore = 0.35*features[0] + 0.25*features[1] + 0.20*features[2] + 0.20*features[3]
			}
		}
		bridgedScore := roundDp(clampF(rustScore*0.85+pyAct*0.15, 0, 100), 2)
		interBridge = InterDataBridge{
			BridgeVerified:    true,
			ConnectedRuntimes: []string{"python", "rust", "golang", "browser-cv", "groq-ai"},
			NormalizedUnits: map[string]string{
				"handSpeedFrame": "unit-norm/frame",
				"handSpeedSec":   "unit-norm/detik",
				"opticalFlow":    "px/frame",
				"featureScale":   "0-100",
			},
			BridgedScore: bridgedScore,
			BridgedMetrics: map[string]float64{
				"aktivitas":        roundDp(features[0], 2),
				"kehalusan":        roundDp(features[1], 2),
				"variasiObjek":     roundDp(features[2], 2),
				"aktivitasTangan":  roundDp(features[3], 2),
				"pythonActivity":   roundDp(pyAct, 2),
			},
			InterBridgeDigest: computeBridgeDigest(bridgedScore, features, req.RustDigest, req.Gpt4NextPattern),
		}
	}()

	// Pekerja 2: Retensi, Degradasi Token AI & Pengaturan Latency
	wg.Add(1)
	go func() {
		defer wg.Done()
		projected := req.WindowTokensUsed + reqComp
		utilPct := roundDp((float64(projected)/float64(budget))*100.0, 2)

		tier := "NOMINAL"
		maxTokens := 900
		reasoning := "low"
		charLimit := 4200
		timeoutMs := 14000
		retryAfterMs := 0
		allowTools := true
		serveFallback := false
		degraded := false
		reason := "Kuota token AI normal; jendela retensi dan latensi optimal."

		if req.UpstreamStatus == 429 || req.Recent429Count >= 2 || projected >= budget {
			tier = "DEGRADED_FALLBACK"
			maxTokens = 0
			reasoning = "none"
			charLimit = 1800
			timeoutMs = 6000
			retryAfterMs = 15000
			allowTools = false
			serveFallback = true
			degraded = true
			reason = "Degradasi token AI terdeteksi (429 / batas OTPM tercapai); beralih ke fallback deterministik Golang + GC."
		} else if req.UpstreamStatus >= 500 || req.UpstreamStatus == 504 {
			tier = "DEGRADED_FALLBACK"
			maxTokens = 0
			reasoning = "none"
			charLimit = 1800
			timeoutMs = 7000
			retryAfterMs = 8000
			allowTools = false
			serveFallback = true
			degraded = true
			reason = "Layanan AI upstream mengalami gangguan/timeout; fallback deterministik Golang aktif."
		} else if utilPct >= 55.0 || req.Recent429Count == 1 {
			tier = "CONSERVE"
			maxTokens = 480
			reasoning = "none"
			charLimit = 2400
			timeoutMs = 10000
			retryAfterMs = 1500
			allowTools = true
			serveFallback = false
			degraded = true
			reason = "Mode konservasi token aktif: pemangkasan max_completion_tokens & konteks oleh Golang."
		}

		deg = TokenDegradationState{
			Tier:                        tier,
			Degraded:                    degraded,
			RecommendedMaxCompletion:    maxTokens,
			RecommendedReasoningEffort:  reasoning,
			RecommendedPayloadCharLimit: charLimit,
			AllowToolCalls:              allowTools,
			ShouldServeFallback:         serveFallback,
			Reason:                      reason,
		}

		evicted := req.ExpiredEntries
		retained := req.RetainedEntries - evicted
		if retained < 0 {
			retained = 0
		}
		if retained > maxEntries {
			evicted += retained - maxEntries
			retained = maxEntries
		}
		compacted := 0
		if req.RawPayloadChars > charLimit {
			compacted = req.RawPayloadChars - charLimit
		}

		shouldGC := req.ForceGC || degraded || evicted > 0 || compacted > 0 || req.RetainedEntries >= maxEntries
		triggerReason := "periodic_hygiene"
		if deg.Degraded {
			triggerReason = "ai_token_degradation_mitigation"
		} else if evicted > 0 || req.RetainedEntries >= maxEntries {
			triggerReason = "retention_ring_buffer_pressure"
		}

		var memBefore, memAfter runtime.MemStats
		runtime.ReadMemStats(&memBefore)
		if shouldGC {
			runtime.GC()
		}
		runtime.ReadMemStats(&memAfter)

		released := uint64(0)
		if memBefore.HeapAlloc > memAfter.HeapAlloc {
			released = memBefore.HeapAlloc - memAfter.HeapAlloc
		}

		gcStats = GarbageCollectorStats{
			GCTriggered:           shouldGC,
			TriggerReason:         triggerReason,
			EvictedEntries:        evicted,
			CompactedContextChars: compacted,
			NumGC:                 memAfter.NumGC,
			HeapAllocBytes:        memAfter.HeapAlloc,
			HeapReleasedBytes:     released,
		}

		ret = RetentionPolicy{
			RetentionWindowSec: windowSec,
			MaxRetainedEntries: maxEntries,
			RetainedAfterGC:    retained,
			WindowTokensUsed:   req.WindowTokensUsed,
			WindowBudgetTokens: budget,
			UtilizationPct:     utilPct,
		}

		if retryAfterMs > 0 && deg.ShouldServeFallback {
			_ = retryAfterMs
		}
	}()

	wg.Wait()

	if deg.ShouldServeFallback {
		fallback = FallbackState{
			Active:          true,
			Provider:        "golang-deterministic-resilience-fallback",
			FallbackSummary: buildFallbackIndonesianSummary(interBridge.BridgedScore, features, req, deg.Tier),
		}
	} else {
		fallback = FallbackState{
			Active:   false,
			Provider: "golang-resilience-standby",
		}
	}

	elapsedMs := roundDp(float64(time.Since(start).Microseconds())/1000.0, 3)
	recTimeout := 14000
	retryMs := 0
	if deg.Tier == "CONSERVE" {
		recTimeout = 10000
		retryMs = 1500
	} else if deg.Tier == "DEGRADED_FALLBACK" {
		recTimeout = 6000
		retryMs = 15000
	}

	return BridgeResponse{
		BridgeProtocol: "motionlens-golang-resilience-v1",
		Runtime:        "golang-latency-retention-gc-fallback",
		Role:           "latency, retensi, fallback, garbage collector degradasi token AI, bridge antar data",
		Latency: LatencyControl{
			BridgeLatencyMs:      elapsedMs,
			RecommendedTimeoutMs: recTimeout,
			RetryAfterMs:         retryMs,
			ConcurrencyWorkers:   2,
		},
		Retention:        ret,
		GarbageCollector: gcStats,
		TokenDegradation: deg,
		InterDataBridge:  interBridge,
		Fallback:         fallback,
	}
}

func main() {
	inlineArg := flag.String("json", "", "Payload JSON langsung")
	flag.Parse()

	rawInput := strings.TrimSpace(*inlineArg)
	if rawInput == "" && flag.NArg() > 0 && flag.Arg(0) != "-" {
		rawInput = strings.TrimSpace(flag.Arg(0))
	}
	if rawInput == "" {
		bytes, err := io.ReadAll(os.Stdin)
		if err != nil {
			fmt.Fprintf(os.Stderr, "gagal membaca stdin: %v\n", err)
			os.Exit(1)
		}
		rawInput = strings.TrimSpace(string(bytes))
	}
	if rawInput == "" {
		fmt.Fprintln(os.Stderr, "penggunaan: motionlens-go '{\"features\":[70,85,60,80],\"windowTokensUsed\":1200}'")
		os.Exit(1)
	}

	var rawMap map[string]interface{}
	if err := json.Unmarshal([]byte(rawInput), &rawMap); err == nil {
		if m, ok := rawMap["mode"].(string); ok && (m == "kv_suite" || m == "ada_kv" || m == "dms" || m == "echokv" || m == "sim_llm" || m == "kvlink") {
			var kvReq KVRequest
			_ = json.Unmarshal([]byte(rawInput), &kvReq)
			out, err := json.Marshal(RunFullKVSuite(kvReq))
			if err != nil {
				fmt.Fprintf(os.Stderr, "gagal encode kv output: %v\n", err)
				os.Exit(1)
			}
			fmt.Println(string(out))
			return
		}
	}

	var req BridgeRequest
	if err := json.Unmarshal([]byte(rawInput), &req); err != nil {
		fmt.Fprintf(os.Stderr, "JSON input tidak valid: %v\n", err)
		os.Exit(1)
	}

	resp := evaluateResilienceBridge(req)
	out, err := json.Marshal(resp)
	if err != nil {
		fmt.Fprintf(os.Stderr, "gagal encode output: %v\n", err)
		os.Exit(1)
	}
	fmt.Println(string(out))
}
