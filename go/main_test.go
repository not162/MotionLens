package main

import "testing"

func TestEvaluateResilienceBridgeGo(t *testing.T) {
	nominalReq := BridgeRequest{
		Mode:                      "resilience_bridge",
		Features:                  []float64{68, 84, 60, 90},
		PythonFlow:                map[string]float64{"activity": 70.0, "smoothness": 86.0},
		VerifiedScore:             75.5,
		RustDigest:                "fnv1a-12345678",
		Gpt4NextPattern:           "HAND_OPEN_5",
		WindowTokensUsed:          900,
		WindowBudgetTokens:        5500,
		RequestedCompletionTokens: 900,
		RetainedEntries:           8,
		MaxRetainedEntries:        48,
	}

	nom := evaluateResilienceBridge(nominalReq)
	if !nom.InterDataBridge.BridgeVerified {
		t.Fatal("InterDataBridge.BridgeVerified seharusnya true")
	}
	if nom.TokenDegradation.Tier != "NOMINAL" {
		t.Fatalf("Tier nominal tidak sesuai: %s", nom.TokenDegradation.Tier)
	}
	if nom.Fallback.Active {
		t.Fatal("Fallback seharusnya tidak aktif saat kondisi nominal")
	}

	degradedReq := BridgeRequest{
		Mode:                      "resilience_bridge",
		Features:                  []float64{68, 84, 60, 90},
		Classes:                   []string{"person", "apple", "cup"},
		UpstreamStatus:            429,
		Recent429Count:            2,
		WindowTokensUsed:          5200,
		WindowBudgetTokens:        5500,
		RequestedCompletionTokens: 900,
		RawPayloadChars:           6400,
		RetainedEntries:           54,
		ExpiredEntries:            12,
		MaxRetainedEntries:        48,
		ForceGC:                   true,
	}

	deg := evaluateResilienceBridge(degradedReq)
	if deg.TokenDegradation.Tier != "DEGRADED_FALLBACK" {
		t.Fatalf("Tier degradasi tidak sesuai: %s", deg.TokenDegradation.Tier)
	}
	if !deg.GarbageCollector.GCTriggered || deg.GarbageCollector.EvictedEntries < 12 {
		t.Fatalf("GarbageCollector wajib aktif dan mengevict entri kedaluwarsa")
	}
	if deg.Retention.RetainedAfterGC > 48 {
		t.Fatalf("Retensi melebihi batas ring buffer: %d", deg.Retention.RetainedAfterGC)
	}
	if !deg.Fallback.Active || deg.Fallback.FallbackSummary == "" {
		t.Fatal("Fallback deterministik wajib aktif saat degradasi token AI 429")
	}
}
