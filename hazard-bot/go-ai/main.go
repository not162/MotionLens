// Server HTTP Golang untuk API & Pengawasan Etika AI (LLM Oversight) HazardBot
// Menjalankan Groq qwen/qwen3.8-27b + Tool Calling + Reasoning dengan optimasi 5 metode KV Cache
package main

import (
	"bytes"
	"encoding/json"
	"fmt"
	"io"
	"log"
	"net/http"
	"os"
	"regexp"
	"runtime"
	"strings"
	"time"
)

const (
	groqURL         = "https://api.groq.com/openai/v1/chat/completions"
	defaultHBModel  = "qwen/qwen3.8-27b"
)

var gskMask = regexp.MustCompile(`gsk_[A-Za-z0-9_-]{8,}`)

func cleanHBEnv(key string) string {
	v := strings.TrimSpace(os.Getenv(key))
	v = strings.TrimLeft(v, "\ufeff\r\n ")
	return strings.TrimRight(v, "\r\n ")
}

func writeHBJson(w http.ResponseWriter, status int, payload interface{}) {
	w.Header().Set("Content-Type", "application/json; charset=utf-8")
	w.Header().Set("Cache-Control", "no-store")
	w.Header().Set("X-HazardBot-Go-AI", "active")
	w.WriteHeader(status)
	_ = json.NewEncoder(w).Encode(payload)
}

func runHazardGoTool(name, rawArgs string, kv FullKVSuiteResult) interface{} {
	var args map[string]interface{}
	_ = json.Unmarshal([]byte(rawArgs), &args)
	switch name {
	case "get_safety_thresholds":
		return map[string]interface{}{
			"standards":           []string{"ISO 42001", "ISO/TS 15066", "IEC 61508"},
			"estopDistanceMeters": 0.8,
			"cautionDistanceMeters": 2.0,
			"maxSafeGasPpm":       50.0,
		}
	case "optimize_kv_cache_suite":
		return kv
	case "classify_detected_objects":
		return map[string]interface{}{
			"status": "classified",
			"runtime": "golang",
			"labels": args["labels"],
		}
	case "get_probabilistic_seg_and_calibration":
		return map[string]interface{}{
			"deviceTier":       "cpu_constrained_optimized",
			"validatedWeights": []float64{0.35, 0.25, 0.20, 0.20},
		}
	default:
		return map[string]string{"error": "Tool tidak dikenal: " + name}
	}
}

func handleOversight(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		writeHBJson(w, http.StatusMethodNotAllowed, map[string]string{"error": "Gunakan POST."})
		return
	}
	raw, _ := io.ReadAll(io.LimitReader(r.Body, 1<<20))
	var req map[string]interface{}
	if err := json.Unmarshal(raw, &req); err != nil {
		writeHBJson(w, http.StatusBadRequest, map[string]string{"error": "JSON tidak valid."})
		return
	}

	actionType, _ := req["actionType"].(string)
	locale, _ := req["locale"].(string)
	if locale == "" {
		locale = "id"
	}
	cmdText, _ := req["commandText"].(string)
	safetyState, _ := req["safetyState"].(string)

	kvReport := RunFullKVSuite(KVRequest{
		TaskSummary: fmt.Sprintf("hazard_oversight:%s:%s", actionType, safetyState),
		EdgeNodeID:  "hazard-go-oversight-01",
		KVSegments: []KVLinkSegmentReq{
			{ID: "iso_42001_policy", Length: 28},
			{ID: "rust_multisensor_safety", Length: 18},
			{ID: "operator_voice_qc", Length: 14},
		},
	})

	apiKey := cleanHBEnv("GROQ_API_KEY")
	model := cleanHBEnv("GROQ_MODEL")
	if model == "" {
		model = defaultHBModel
	}
	if apiKey == "" {
		writeHBJson(w, http.StatusOK, map[string]interface{}{
			"runtime":      "golang",
			"decision":     "BLOCK",
			"layer":        "llm_oversight_fail_closed",
			"failClosed":   true,
			"reason":       "GROQ_API_KEY belum tersedia di Golang AI service (fail-closed).",
			"standards":    []string{"ISO 42001", "IEC 61508"},
			"kvCacheSuite": kvReport,
		})
		return
	}

	sysPrompt := "You are an industrial safety & AI ethics auditor compliant with ISO 42001 and ISO/TS 15066 (Golang AI Gateway + 5 KV optimizations). Respond ONLY with valid JSON: {\"decision\":\"ALLOW\"|\"CAUTION\"|\"BLOCK\",\"reason\":\"short explanation in target locale\",\"standards\":[\"ISO 42001\",\"ISO/TS 15066\"]}."
	payloadBytes, _ := json.Marshal(req)
	messages := []map[string]interface{}{
		{"role": "system", "content": sysPrompt},
		{"role": "user", "content": string(payloadBytes)},
	}
	tools := []map[string]interface{}{
		{
			"type": "function",
			"function": map[string]interface{}{
				"name":        "get_safety_thresholds",
				"description": "Retrieve ISO 42001 and ISO/TS 15066 industrial thresholds.",
				"parameters":  map[string]interface{}{"type": "object", "properties": map[string]interface{}{}},
			},
		},
		{
			"type": "function",
			"function": map[string]interface{}{
				"name":        "optimize_kv_cache_suite",
				"description": "Compute Ada-KV, DMS, EchoKV, Sim-LLM, and KVLink KV cache metrics.",
				"parameters":  map[string]interface{}{"type": "object", "properties": map[string]interface{}{}},
			},
		},
		{
			"type": "function",
			"function": map[string]interface{}{
				"name":        "classify_detected_objects",
				"description": "Classify detected objects near human operator.",
				"parameters": map[string]interface{}{
					"type": "object",
					"properties": map[string]interface{}{
						"labels": map[string]interface{}{"type": "array", "items": map[string]string{"type": "string"}},
					},
				},
			},
		},
		{
			"type": "function",
			"function": map[string]interface{}{
				"name":        "get_probabilistic_seg_and_calibration",
				"description": "Inspect calibration weights.",
				"parameters":  map[string]interface{}{"type": "object", "properties": map[string]interface{}{}},
			},
		},
	}

	client := &http.Client{Timeout: 20 * time.Second}
	executedTools := []string{}
	reasoningParts := []string{}
	var finalParsed map[string]interface{}

	for round := 0; round < 3; round++ {
		tcMode := "auto"
		if round > 0 {
			tcMode = "none"
		}
		reqBody := map[string]interface{}{
			"model":                 model,
			"temperature":           0.2,
			"max_completion_tokens": 700,
			"messages":              messages,
			"tools":                 tools,
			"tool_choice":           tcMode,
		}
		if strings.Contains(strings.ToLower(model), "qwen3") {
			effort := "low"
			if round >= 2 {
				effort = "none"
			}
			reqBody["reasoning_effort"] = effort
			reqBody["reasoning_format"] = "parsed"
		}
		b, _ := json.Marshal(reqBody)
		hReq, _ := http.NewRequest(http.MethodPost, groqURL, bytes.NewReader(b))
		hReq.Header.Set("Content-Type", "application/json")
		hReq.Header.Set("Authorization", "Bearer "+apiKey)

		resp, err := client.Do(hReq)
		if err != nil {
			break
		}
		rb, _ := io.ReadAll(resp.Body)
		resp.Body.Close()
		if resp.StatusCode != 200 {
			writeHBJson(w, http.StatusOK, map[string]interface{}{
				"runtime":      "golang",
				"decision":     "BLOCK",
				"layer":        "llm_oversight_fail_closed",
				"failClosed":   true,
				"errorCode":    fmt.Sprintf("HTTP_%d", resp.StatusCode),
				"reason":       gskMask.ReplaceAllString(fmt.Sprintf("Golang AI oversight HTTP %d", resp.StatusCode), "gsk_[REDACTED]"),
				"standards":    []string{"ISO 42001", "IEC 61508"},
				"kvCacheSuite": kvReport,
			})
			return
		}

		var groq struct {
			Choices []struct {
				Message struct {
					Content          string `json:"content"`
					Reasoning        string `json:"reasoning"`
					ReasoningContent string `json:"reasoning_content"`
					ToolCalls        []struct {
						ID       string `json:"id"`
						Type     string `json:"type"`
						Function struct {
							Name      string `json:"name"`
							Arguments string `json:"arguments"`
						} `json:"function"`
					} `json:"tool_calls"`
				} `json:"message"`
			} `json:"choices"`
		}
		if err := json.Unmarshal(rb, &groq); err != nil || len(groq.Choices) == 0 {
			break
		}
		msg := groq.Choices[0].Message
		rText := strings.TrimSpace(msg.Reasoning)
		if rText == "" {
			rText = strings.TrimSpace(msg.ReasoningContent)
		}
		if rText != "" {
			reasoningParts = append(reasoningParts, rText)
		} else if sIdx := strings.Index(msg.Content, "<think>"); sIdx >= 0 {
			if eIdx := strings.Index(msg.Content[sIdx:], "</think>"); eIdx > 7 {
				reasoningParts = append(reasoningParts, strings.TrimSpace(msg.Content[sIdx+7:sIdx+eIdx]))
				msg.Content = strings.TrimSpace(msg.Content[:sIdx] + msg.Content[sIdx+eIdx+8:])
			}
		}
		if len(msg.ToolCalls) > 0 && round < 2 {
			for i := range msg.ToolCalls {
				if msg.ToolCalls[i].Type == "" {
					msg.ToolCalls[i].Type = "function"
				}
			}
			messages = append(messages, map[string]interface{}{
				"role":       "assistant",
				"content":    msg.Content,
				"tool_calls": msg.ToolCalls,
			})
			for _, tc := range msg.ToolCalls {
				executedTools = append(executedTools, tc.Function.Name)
				out := runHazardGoTool(tc.Function.Name, tc.Function.Arguments, kvReport)
				ob, _ := json.Marshal(out)
				messages = append(messages, map[string]interface{}{
					"role":         "tool",
					"tool_call_id": tc.ID,
					"content":      string(ob),
				})
			}
			continue
		}

		content := strings.TrimSpace(msg.Content)
		if start := strings.Index(content, "{"); start >= 0 {
			if end := strings.LastIndex(content, "}"); end > start {
				_ = json.Unmarshal([]byte(content[start:end+1]), &finalParsed)
			}
		}
		break
	}

	if finalParsed == nil {
		writeHBJson(w, http.StatusOK, map[string]interface{}{
			"runtime":      "golang",
			"decision":     "BLOCK",
			"layer":        "llm_oversight_fail_closed",
			"failClosed":   true,
			"reason":       "Respons oversight LLM tidak terurai JSON (fail-closed).",
			"standards":    []string{"ISO 42001", "IEC 61508"},
			"kvCacheSuite": kvReport,
		})
		return
	}

	finalParsed["runtime"] = "golang"
	finalParsed["layer"] = "llm_oversight"
	finalParsed["model"] = model
	finalParsed["commandSummary"] = cmdText
	finalParsed["toolCallsExecuted"] = executedTools
	finalParsed["reasoning"] = strings.Join(reasoningParts, "\n\n")
	finalParsed["kvCacheSuite"] = kvReport
	writeHBJson(w, http.StatusOK, finalParsed)
}

func handleHBKV(w http.ResponseWriter, r *http.Request) {
	var req KVRequest
	if r.Method == http.MethodPost {
		raw, _ := io.ReadAll(io.LimitReader(r.Body, 1<<20))
		if len(bytes.TrimSpace(raw)) > 0 {
			_ = json.Unmarshal(raw, &req)
		}
	}
	mode := strings.ToLower(strings.TrimSpace(r.URL.Query().Get("method")))
	switch mode {
	case "ada_kv", "ada":
		writeHBJson(w, http.StatusOK, RunAdaKV(req.HeadAttentions, req.TotalBudget))
	case "dms":
		writeHBJson(w, http.StatusOK, RunDMS(req.TokenKeys, req.DMSTrainingSteps, req.DMSTargetCompression))
	case "echokv":
		writeHBJson(w, http.StatusOK, RunEchoKV(req.LayerHeadKeys, req.EchoSimilarityThreshold))
	case "sim_llm", "simllm":
		writeHBJson(w, http.StatusOK, RunSimLLM(req.TaskSummary, req.EdgeNodeID, req.TaskVector))
	case "kvlink":
		writeHBJson(w, http.StatusOK, RunKVLink(req.KVSegments, req.LinkTokensPerBoundary))
	default:
		writeHBJson(w, http.StatusOK, RunFullKVSuite(req))
	}
}

func main() {
	mux := http.NewServeMux()
	mux.HandleFunc("/_vercel/ping", func(w http.ResponseWriter, r *http.Request) {
		writeHBJson(w, http.StatusOK, map[string]bool{"ok": true})
	})
	mux.HandleFunc("/api/go/health", func(w http.ResponseWriter, r *http.Request) {
		var m runtime.MemStats
		runtime.ReadMemStats(&m)
		writeHBJson(w, http.StatusOK, map[string]interface{}{
			"ok":            true,
			"runtime":       "golang",
			"service":       "hazard-bot-go-ai",
			"goVersion":     runtime.Version(),
			"numGc":         m.NumGC,
			"kvMethods":     []string{"Ada-KV", "DMS", "EchoKV", "Sim-LLM", "KVLink"},
		})
	})
	mux.HandleFunc("/api/go/oversight", handleOversight)
	mux.HandleFunc("/api/go/voice-oversight", handleOversight)
	mux.HandleFunc("/api/go/kv-optimize", handleHBKV)
	mux.HandleFunc("/api/go/kv-benchmark", handleHBKV)
	mux.HandleFunc("/", handleHBKV)

	port := strings.TrimSpace(os.Getenv("PORT"))
	if port == "" {
		port = "3000"
	}
	log.Fatal(http.ListenAndServe(":"+port, mux))
}
