// Command mockvllm is a tiny OpenAI-compatible stand-in for a vLLM server,
// used to exercise the benchmark locally without a GPU.
//
// It implements the endpoints the benchmark touches:
//
//	GET  /health
//	GET  /v1/models
//	POST /v1/chat/completions   (both normal and SSE streaming)
//
// Usage: go run ./cmd/mockvllm -addr :8000
package main

import (
	"encoding/json"
	"flag"
	"fmt"
	"log"
	"math/rand"
	"net/http"
	"strings"
	"time"
)

func main() {
	addr := flag.String("addr", ":8000", "listen address")
	minMS := flag.Int("min-ms", 40, "minimum simulated latency (ms)")
	jitterMS := flag.Int("jitter-ms", 120, "additional random latency (ms)")
	flag.Parse()

	mux := http.NewServeMux()
	mux.HandleFunc("/health", func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusOK)
	})
	mux.HandleFunc("/v1/models", func(w http.ResponseWriter, r *http.Request) {
		writeJSON(w, map[string]any{
			"object": "list",
			"data": []map[string]any{
				{"id": "mock-vllm-model", "object": "model"},
			},
		})
	})
	mux.HandleFunc("/v1/chat/completions", func(w http.ResponseWriter, r *http.Request) {
		var req struct {
			Model     string `json:"model"`
			Stream    bool   `json:"stream"`
			MaxTokens int    `json:"max_tokens"`
			Messages  []struct {
				Role    string `json:"role"`
				Content string `json:"content"`
			} `json:"messages"`
		}
		if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
			http.Error(w, err.Error(), http.StatusBadRequest)
			return
		}

		// Simulate base (queue/prefill) latency.
		time.Sleep(time.Duration(*minMS+rand.Intn(*jitterMS+1)) * time.Millisecond)

		// Produce a small canned reply; size loosely tracks max_tokens.
		n := 12 + rand.Intn(20)
		if req.MaxTokens > 0 && req.MaxTokens < n {
			n = req.MaxTokens
		}
		words := make([]string, n)
		for i := range words {
			words[i] = sampleWords[rand.Intn(len(sampleWords))]
		}
		content := strings.Join(words, " ") + "."

		promptTokens := 0
		for _, m := range req.Messages {
			promptTokens += len(strings.Fields(m.Content))
		}

		if req.Stream {
			streamReply(w, content)
			return
		}
		writeJSON(w, map[string]any{
			"id":      "chatcmpl-mock",
			"object":  "chat.completion",
			"model":   req.Model,
			"choices": []map[string]any{{"index": 0, "message": map[string]any{"role": "assistant", "content": content}, "finish_reason": "stop"}},
			"usage": map[string]any{
				"prompt_tokens":     promptTokens,
				"completion_tokens": n,
				"total_tokens":      promptTokens + n,
			},
		})
	})

	log.Printf("mock vLLM listening on %s", *addr)
	log.Fatal(http.ListenAndServe(*addr, mux))
}

// streamReply emits the content as OpenAI-style SSE chunks, one word per chunk.
func streamReply(w http.ResponseWriter, content string) {
	fl, ok := w.(http.Flusher)
	if !ok {
		http.Error(w, "streaming unsupported", http.StatusInternalServerError)
		return
	}
	w.Header().Set("Content-Type", "text/event-stream")
	w.Header().Set("Cache-Control", "no-cache")

	for i, word := range strings.Fields(content) {
		piece := word
		if i > 0 {
			piece = " " + word
		}
		chunk := map[string]any{
			"choices": []map[string]any{{"index": 0, "delta": map[string]any{"content": piece}}},
		}
		b, _ := json.Marshal(chunk)
		fmt.Fprintf(w, "data: %s\n\n", b)
		fl.Flush()
		time.Sleep(time.Duration(5+rand.Intn(15)) * time.Millisecond) // inter-token delay
	}
	fmt.Fprint(w, "data: [DONE]\n\n")
	fl.Flush()
}

func writeJSON(w http.ResponseWriter, v any) {
	w.Header().Set("Content-Type", "application/json")
	_ = json.NewEncoder(w).Encode(v)
}

var sampleWords = []string{
	"indexes", "throughput", "latency", "agent", "context", "tokens", "scaling",
	"cache", "prefill", "decode", "pipeline", "concurrency", "reasonable", "tradeoff",
	"consider", "however", "therefore", "approach", "system", "request", "response",
}
