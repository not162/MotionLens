package main

import "testing"

func TestEvaluateHybridGo(t *testing.T) {
	req := HybridRequest{
		Mode:          "gpt4_looped_hybrid",
		Features:      []float64{68, 84, 60, 90},
		PatternTokens: []int{2, 6, 14, 18, 24, 30},
		MaxLoops:      4,
		PythonFlow:    map[string]float64{"activity": 70.0, "smoothness": 86.0},
	}

	res := evaluateHybrid(req)
	if !res.RuntimeCombineVerified {
		t.Fatal("RuntimeCombineVerified seharusnya true")
	}
	if res.LoopsExecuted < 1 || res.LoopsExecuted > 4 {
		t.Fatalf("LoopsExecuted di luar batas: %d", res.LoopsExecuted)
	}
	if len(res.Gpt4TopPredictions) != 3 {
		t.Fatalf("Jumlah prediksi top GPT-4 harus 3, dapat %d", len(res.Gpt4TopPredictions))
	}
	if res.CausalPerplexity <= 0 {
		t.Fatalf("CausalPerplexity tidak valid: %f", res.CausalPerplexity)
	}
}
