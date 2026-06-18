// Package config loads benchmark settings from a .env file and CLI flags.
//
// Precedence (highest first): CLI flag > process env > .env file > default.
package config

import (
	"bufio"
	"flag"
	"fmt"
	"os"
	"strings"
	"time"
)

// Config holds every knob the benchmark needs.
type Config struct {
	// vLLM connection (from .env / flags).
	BaseURL string // e.g. http://gpu-host:8000  (no /v1 suffix)
	Model   string // model name as registered on the vLLM server
	APIKey  string // bearer token; empty for unauthenticated servers

	// Load shape.
	Conversations int // total 2-agent conversations to run
	Concurrency   int // max conversations running at once (goroutines)
	Turns         int // LLM calls (agent replies) per conversation
	Warmup        int // discarded warmup calls before timing starts

	// Sampling.
	MaxTokens   int
	Temperature float64
	TopP        float64
	TopK        int

	// Execution.
	Stream   bool          // stream tokens to measure TTFT (token usage becomes approximate)
	Timeout  time.Duration // per-request timeout
	Scenario string        // "all" rotates scenarios, otherwise pins one by name
	Seed     int64         // reproducible scenario / shuffling

	// Output.
	JSONOut  string // write aggregate report as JSON to this path
	CSVOut   string // write raw per-call samples as CSV to this path
	Progress bool   // live progress on stderr

	// Preflight-only modes.
	Health     bool // GET /health then exit
	ListModels bool // GET /v1/models then exit
	Explain    bool // print metric definitions then exit
}

// Load parses .env (path from -env, default ".env") and CLI flags into a Config.
func Load() (*Config, error) {
	// First pass: find -env so the .env can seed flag defaults.
	envPath := ".env"
	for i, a := range os.Args[1:] {
		if a == "-env" || a == "--env" {
			if i+2 <= len(os.Args[1:]) {
				envPath = os.Args[1:][i+1]
			}
		} else if strings.HasPrefix(a, "-env=") {
			envPath = strings.TrimPrefix(a, "-env=")
		} else if strings.HasPrefix(a, "--env=") {
			envPath = strings.TrimPrefix(a, "--env=")
		}
	}

	dotenv, err := loadDotEnv(envPath)
	if err != nil {
		return nil, err
	}
	get := func(keys ...string) string {
		for _, k := range keys {
			if v, ok := os.LookupEnv(k); ok && v != "" {
				return v
			}
			if v, ok := dotenv[k]; ok && v != "" {
				return v
			}
		}
		return ""
	}

	cfg := &Config{}
	fs := flag.NewFlagSet("aibenchmark", flag.ContinueOnError)
	fs.StringVar(&cfg.BaseURL, "url", get("VLLM_BASE_URL", "VLLM_URL", "OPENAI_BASE_URL"), "vLLM base URL (no /v1), overrides .env")
	fs.StringVar(&cfg.Model, "model", get("VLLM_MODEL", "MODEL", "OPENAI_MODEL"), "model name, overrides .env")
	fs.StringVar(&cfg.APIKey, "key", get("VLLM_API_KEY", "OPENAI_API_KEY", "API_KEY"), "API key, overrides .env")

	fs.IntVar(&cfg.Conversations, "conversations", 8, "total 2-agent conversations to run")
	fs.IntVar(&cfg.Concurrency, "concurrency", 0, "max concurrent conversations (0 = min(conversations,8))")
	fs.IntVar(&cfg.Turns, "turns", 6, "agent replies (LLM calls) per conversation")
	fs.IntVar(&cfg.Warmup, "warmup", 1, "warmup calls excluded from stats")

	fs.IntVar(&cfg.MaxTokens, "max-tokens", 256, "max tokens generated per reply")
	fs.Float64Var(&cfg.Temperature, "temperature", 0.7, "sampling temperature")
	fs.Float64Var(&cfg.TopP, "top-p", 0, "vLLM top_p (0 = server default)")
	fs.IntVar(&cfg.TopK, "top-k", 0, "vLLM top_k (0 = server default)")

	fs.BoolVar(&cfg.Stream, "stream", false, "stream tokens to measure TTFT (token counts become approximate)")
	fs.DurationVar(&cfg.Timeout, "timeout", 60*time.Second, "per-request timeout")
	fs.StringVar(&cfg.Scenario, "scenario", "all", `scenario name or "all" to rotate`)
	fs.Int64Var(&cfg.Seed, "seed", 1, "random seed for scenario rotation")

	fs.StringVar(&cfg.JSONOut, "json", "", "write aggregate report as JSON to this path")
	fs.StringVar(&cfg.CSVOut, "csv", "", "write raw per-call samples as CSV to this path")
	fs.BoolVar(&cfg.Progress, "progress", true, "show live progress on stderr")

	fs.BoolVar(&cfg.Health, "health", false, "check vLLM /health and exit")
	fs.BoolVar(&cfg.ListModels, "list-models", false, "list models from /v1/models and exit")
	fs.BoolVar(&cfg.Explain, "explain", false, "print what each reported statistic means, then exit")

	// Declared so -env shows in -help; value already consumed above.
	fs.String("env", envPath, "path to .env file")

	if err := fs.Parse(os.Args[1:]); err != nil {
		return nil, err
	}

	cfg.BaseURL = normalizeURL(cfg.BaseURL)

	if cfg.Concurrency <= 0 {
		cfg.Concurrency = min(cfg.Conversations, 8)
	}
	if cfg.Concurrency > cfg.Conversations {
		cfg.Concurrency = cfg.Conversations
	}
	return cfg, nil
}

// normalizeURL ensures the base URL has an http(s) scheme and no trailing slash.
// Without a scheme, "host:8000/v1/..." fails url parsing ("first path segment
// in URL cannot contain colon").
func normalizeURL(u string) string {
	u = strings.TrimSpace(u)
	if u == "" {
		return u
	}
	if !strings.HasPrefix(u, "http://") && !strings.HasPrefix(u, "https://") {
		u = "http://" + u
	}
	return strings.TrimRight(u, "/")
}

// Validate checks the config is runnable (not needed for -health/-list-models which only need URL).
func (c *Config) Validate() error {
	if c.BaseURL == "" {
		return fmt.Errorf("missing vLLM URL: set VLLM_BASE_URL in .env or pass -url")
	}
	if c.Health || c.ListModels {
		return nil
	}
	if c.Model == "" {
		return fmt.Errorf("missing model: set VLLM_MODEL in .env or pass -model")
	}
	if c.Conversations <= 0 {
		return fmt.Errorf("conversations must be > 0")
	}
	if c.Turns <= 0 {
		return fmt.Errorf("turns must be > 0")
	}
	return nil
}

// loadDotEnv parses a KEY=VALUE file. Missing file is not an error (flags/env may suffice).
func loadDotEnv(path string) (map[string]string, error) {
	out := map[string]string{}
	f, err := os.Open(path)
	if err != nil {
		if os.IsNotExist(err) {
			return out, nil
		}
		return nil, err
	}
	defer f.Close()

	sc := bufio.NewScanner(f)
	for sc.Scan() {
		line := strings.TrimSpace(sc.Text())
		if line == "" || strings.HasPrefix(line, "#") {
			continue
		}
		line = strings.TrimPrefix(line, "export ")
		eq := strings.IndexByte(line, '=')
		if eq < 0 {
			continue
		}
		key := strings.TrimSpace(line[:eq])
		val := strings.TrimSpace(line[eq+1:])
		// Strip surrounding quotes.
		if len(val) >= 2 {
			if (val[0] == '"' && val[len(val)-1] == '"') || (val[0] == '\'' && val[len(val)-1] == '\'') {
				val = val[1 : len(val)-1]
			}
		}
		out[key] = val
	}
	return out, sc.Err()
}
