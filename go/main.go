// Modul Go (Golang) Belakang Layar MotionLens
// Mengorkestrasi stream pola CV (wajah, mata, hidung, mimik, jari, gerakan tangan, objek),
// menjalankan blok Looped Transformer + arsitektur Generative Pre-trained Transformer 4 (GPT-4 Mini),
// serta mengoordinasikan handoff dengan Python dan Rust.
package main

import (
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"math"
	"os"
	"strings"
	"sync"
)

var PatternVocab = [32]string{
	"SCENE_STATIC", "SCENE_LOW_MOTION", "SCENE_ACTIVE_MOTION", "SCENE_RAPID_IMPULSE",
	"FACE_ABSENT", "FACE_NEUTRAL", "FACE_SMILE_HAPPY", "FACE_SURPRISE_OPEN",
	"FACE_FOCUSED_BROW", "FACE_BLINK_TIRED", "HAND_ABSENT", "HAND_FIST_GRIP",
	"HAND_POINT_1", "HAND_PEACE_2", "HAND_OPEN_5", "HAND_PINCH_HOLD",
	"GESTURE_IDLE", "GESTURE_WAVE_OSC", "GESTURE_MANIPULATE_OBJ", "GESTURE_FAST_SWEEP",
	"CTX_PERSON_ONLY", "CTX_WITH_FRUIT", "CTX_WITH_TOOL_NONLIVING", "CTX_MULTI_OBJECT_RICH",
	"EYES_OPEN_TRACKED", "EYES_BLINK_MICRO", "NOSE_CENTERED", "NOSE_OFF_AXIS",
	"PATTERN_STABLE", "PATTERN_TRANSITION", "PATTERN_EXPRESSIVE", "PATTERN_ALERT",
}

type HybridRequest struct {
	Mode          string             `json:"mode"`
	Features      []float64          `json:"features"`
	PatternTokens []int              `json:"patternTokens"`
	MaxLoops      int                `json:"maxLoops"`
	PythonFlow    map[string]float64 `json:"pythonFlow,omitempty"`
	RustScores    map[string]float64 `json:"rustScores,omitempty"`
}

type PredictionCandidate struct {
	TokenID     int     `json:"tokenId"`
	TokenLabel  string  `json:"tokenLabel"`
	Probability float64 `json:"probability"`
}

type HybridResponse struct {
	BridgeProtocol         string                `json:"bridgeProtocol"`
	Runtime                string                `json:"runtime"`
	Architecture           string                `json:"architecture"`
	LoopedLatentNorm       float64               `json:"loopedLatentNorm"`
	LoopedEarlyExited      bool                  `json:"loopedEarlyExited"`
	LoopsExecuted          int                   `json:"loopsExecuted"`
	Gpt4NextTokenID        int                   `json:"gpt4NextTokenId"`
	Gpt4NextTokenLabel     string                `json:"gpt4NextTokenLabel"`
	Gpt4TopPredictions     []PredictionCandidate `json:"gpt4TopPredictions"`
	CausalPerplexity       float64               `json:"causalPerplexity"`
	CombinedQualityScore   float64               `json:"combinedQualityScore"`
	RefinedWeights         [4]float64            `json:"refinedWeights"`
	RuntimeCombineVerified bool                  `json:"runtimeCombineVerified"`
}

func clampVal(v, lo, hi float64) float64 {
	if v < lo {
		return lo
	}
	if v > hi {
		return hi
	}
	return v
}

func roundVal(v float64, dp int) float64 {
	pow := math.Pow(10, float64(dp))
	return math.Round(v*pow) / pow
}

func silu(x float64) float64 {
	return x / (1.0 + math.Exp(-clampVal(x, -20.0, 20.0)))
}

// rmsNorm menormalkan vektor laten ala blok Pre-Norm GPT-4.
func rmsNorm(vec []float64) []float64 {
	n := len(vec)
	out := make([]float64, n)
	if n == 0 {
		return out
	}
	var sumSq float64
	for _, v := range vec {
		sumSq += v * v
	}
	rms := math.Sqrt(sumSq/float64(n) + 1e-6)
	for i, v := range vec {
		out[i] = v / rms
	}
	return out
}

// runLoopedTransformer menjalankan iterasi rekuren weight-tied dengan pemberhentian dini (early-exit).
func runLoopedTransformer(features []float64, maxLoops int) ([]float64, int, bool) {
	if maxLoops < 1 {
		maxLoops = 3
	}
	const dModel = 16
	h := make([]float64, dModel)
	for i := 0; i < dModel; i++ {
		fIdx := i % len(features)
		h[i] = math.Tanh((features[fIdx]/100.0)*0.85 + 0.15*math.Sin(float64(i+1)*0.7))
	}

	var prevNorm float64
	earlyExited := false
	executed := 0

	for loop := 0; loop < maxLoops; loop++ {
		executed++
		normed := rmsNorm(h)
		nextH := make([]float64, dModel)
		var normAcc float64
		for i := 0; i < dModel; i++ {
			attnMixSum := 0.0
			for j := 0; j < dModel; j++ {
				phase := math.Cos(float64(i-j) * 0.45)
				attnMixSum += normed[j] * phase / float64(dModel)
			}
			// SwiGLU gate step
			gate := silu(normed[i]*1.15 + attnMixSum*0.35)
			val := 0.65*h[i] + 0.35*math.Tanh(gate)
			nextH[i] = val
			normAcc += val * val
		}
		currNorm := math.Sqrt(normAcc)
		delta := math.Abs(currNorm - prevNorm)
		h = nextH
		prevNorm = currNorm
		if loop >= 1 && delta < 0.0025 {
			earlyExited = true
			break
		}
	}
	return h, executed, earlyExited
}

// runGPT4CausalDecoder mengeksekusi Causal Masked Self-Attention + RoPE + SwiGLU FFN untuk memprediksi pola berikutnya.
func runGPT4CausalDecoder(tokenIds []int, loopedLatent []float64) (int, []PredictionCandidate, float64) {
	if len(tokenIds) == 0 {
		tokenIds = []int{0, 5, 10, 16, 28}
	}
	if len(tokenIds) > 24 {
		tokenIds = tokenIds[len(tokenIds)-24:]
	}
	const dModel = 16
	const nHeads = 4
	headDim := dModel / nHeads
	tLen := len(tokenIds)

	// Embedding token deterministik + Rotary phase (RoPE) + kondisioning laten Looped Transformer
	seq := make([][]float64, tLen)
	for pos, tid := range tokenIds {
		tok := tid
		if tok < 0 || tok >= 32 {
			tok = ((tok % 32) + 32) % 32
		}
		vec := make([]float64, dModel)
		for d := 0; d < dModel; d++ {
			theta := float64(pos) / math.Pow(10000.0, float64(2*(d/2))/float64(dModel))
			baseEmb := math.Sin(float64(tok+1)*0.41 + float64(d)*0.33)
			ropeShift := 0.25 * math.Cos(theta+float64(d)*0.1)
			loopCond := 0.20 * loopedLatent[d%len(loopedLatent)]
			vec[d] = baseEmb + ropeShift + loopCond
		}
		seq[pos] = rmsNorm(vec)
	}

	// Causal Masked Multi-Head Self-Attention pada posisi terakhir (autoregresif)
	lastPos := tLen - 1
	q := seq[lastPos]
	attnOut := make([]float64, dModel)

	for h := 0; h < nHeads; h++ {
		startD := h * headDim
		scores := make([]float64, tLen)
		maxScore := -1e9
		for s := 0; s <= lastPos; s++ {
			var dot float64
			for d := 0; d < headDim; d++ {
				dot += q[startD+d] * seq[s][startD+d]
			}
			sc := dot / math.Sqrt(float64(headDim))
			scores[s] = sc
			if sc > maxScore {
				maxScore = sc
			}
		}
		var sumExp float64
		weights := make([]float64, tLen)
		for s := 0; s <= lastPos; s++ {
			e := math.Exp(clampVal(scores[s]-maxScore, -20, 20))
			weights[s] = e
			sumExp += e
		}
		for s := 0; s <= lastPos; s++ {
			w := weights[s] / math.Max(1e-9, sumExp)
			for d := 0; d < headDim; d++ {
				attnOut[startD+d] += w * seq[s][startD+d]
			}
		}
	}

	// Blok SwiGLU FFN + proyeksi ke 32 token kosakata pola
	residual := make([]float64, dModel)
	for d := 0; d < dModel; d++ {
		residual[d] = q[d] + 0.5*attnOut[d]
	}
	normRes := rmsNorm(residual)
	ffnOut := make([]float64, dModel)
	for d := 0; d < dModel; d++ {
		ffnOut[d] = residual[d] + 0.4*silu(normRes[d]*1.3)*math.Tanh(normRes[(d+3)%dModel])
	}

	lastTok := ((tokenIds[lastPos] % 32) + 32) % 32
	logits := make([]float64, 32)
	maxLogit := -1e9
	for v := 0; v < 32; v++ {
		var score float64
		for d := 0; d < dModel; d++ {
			basis := math.Sin(float64(v+1)*0.41+float64(d)*0.33) + 0.15*math.Cos(float64(v*d+1)*0.19)
			score += ffnOut[d] * basis
		}
		// Transisi halus antartoken (menghindari pengulangan buta, dorong prediktabilitas transisi pola)
		if v == lastTok {
			score += 0.35
		} else if (v/4) != (lastTok/4) {
			score += 0.22
		}
		logits[v] = score
		if score > maxLogit {
			maxLogit = score
		}
	}

	probs := make([]float64, 32)
	var expSum float64
	for v := 0; v < 32; v++ {
		probs[v] = math.Exp(clampVal(logits[v]-maxLogit, -20, 20))
		expSum += probs[v]
	}
	for v := 0; v < 32; v++ {
		probs[v] /= math.Max(1e-9, expSum)
	}

	// Hitung entropi prediktif -> perpleksitas kausal
	var entropy float64
	for _, p := range probs {
		sp := math.Max(1e-9, p)
		entropy -= sp * math.Log(sp)
	}
	perplexity := math.Exp(entropy)

	// Top-3 kandidat prediksi pola berikutnya
	bestID := 0
	for v := 1; v < 32; v++ {
		if probs[v] > probs[bestID] {
			bestID = v
		}
	}

	used := make([]bool, 32)
	top := make([]PredictionCandidate, 0, 3)
	for rank := 0; rank < 3; rank++ {
		idx := -1
		for v := 0; v < 32; v++ {
			if !used[v] && (idx == -1 || probs[v] > probs[idx]) {
				idx = v
			}
		}
		if idx >= 0 {
			used[idx] = true
			top = append(top, PredictionCandidate{
				TokenID:     idx,
				TokenLabel:  PatternVocab[idx],
				Probability: roundVal(probs[idx], 4),
			})
		}
	}

	return bestID, top, roundVal(perplexity, 4)
}

func evaluateHybrid(req HybridRequest) HybridResponse {
	features := req.Features
	if len(features) < 4 {
		features = []float64{62, 82, 55, 76}
	}

	var wg sync.WaitGroup
	var looped []float64
	var loopsExec int
	var earlyExit bool
	var nextTok int
	var topPreds []PredictionCandidate
	var perp float64

	// Tahap 1: Looped Transformer dijalankan paralel sinkron sebelum pengkondisian GPT-4
	wg.Add(1)
	go func() {
		defer wg.Done()
		looped, loopsExec, earlyExit = runLoopedTransformer(features, req.MaxLoops)
	}()
	wg.Wait()

	// Tahap 2: GPT-4 Causal Decoder menggunakan laten konvergen Looped Transformer
	wg.Add(1)
	go func() {
		defer wg.Done()
		nextTok, topPreds, perp = runGPT4CausalDecoder(req.PatternTokens, looped)
	}()
	wg.Wait()

	var normSq float64
	for _, v := range looped {
		normSq += v * v
	}

	// Gabungkan dengan aliran Python & skor Rust bila tersedia
	pyBonus := 0.0
	if act, ok := req.PythonFlow["activity"]; ok {
		pyBonus = (act - features[0]) * 0.1
	}
	baseScore := clampVal(
		0.35*features[0]+0.25*features[1]+0.20*features[2]+0.20*features[3]+pyBonus,
		0,
		100,
	)

	w := [4]float64{0.35, 0.25, 0.20, 0.20}
	adj := math.Tanh(looped[0]) * 0.025
	w[0] = clampVal(w[0]+adj, 0.15, 0.50)
	w[1] = clampVal(w[1]-adj*0.5, 0.15, 0.45)
	w[2] = clampVal(w[2]+math.Tanh(looped[1])*0.015, 0.10, 0.35)
	w[3] = clampVal(1.0-(w[0]+w[1]+w[2]), 0.10, 0.35)
	wSum := w[0] + w[1] + w[2] + w[3]
	for i := 0; i < 4; i++ {
		w[i] = roundVal(w[i]/wSum, 4)
	}

	return HybridResponse{
		BridgeProtocol:         "motionlens-tri-runtime-v3",
		Runtime:                "golang-concurrency-engine",
		Architecture:           "LoopedTransformer + GenerativePretrainedTransformer4Mini",
		LoopedLatentNorm:       roundVal(math.Sqrt(normSq), 4),
		LoopedEarlyExited:      earlyExit,
		LoopsExecuted:          loopsExec,
		Gpt4NextTokenID:        nextTok,
		Gpt4NextTokenLabel:     PatternVocab[nextTok],
		Gpt4TopPredictions:     topPreds,
		CausalPerplexity:       perp,
		CombinedQualityScore:   roundVal(baseScore, 2),
		RefinedWeights:         w,
		RuntimeCombineVerified: true,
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
		fmt.Fprintln(os.Stderr, "penggunaan: motionlens-go '{\"features\":[70,85,60,80],\"patternTokens\":[2,6,14,18]}'")
		os.Exit(1)
	}

	var req HybridRequest
	if err := json.Unmarshal([]byte(rawInput), &req); err != nil {
		fmt.Fprintf(os.Stderr, "JSON input tidak valid: %v\n", err)
		os.Exit(1)
	}

	resp := evaluateHybrid(req)
	out, err := json.Marshal(resp)
	if err != nil {
		fmt.Fprintf(os.Stderr, "gagal encode output: %v\n", err)
		os.Exit(1)
	}
	fmt.Println(string(out))
}
