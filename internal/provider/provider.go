// Package provider builds an AgenticGoKit vLLM model provider and exposes
// lightweight preflight helpers (health check, model listing).
package provider

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"strings"
	"time"

	"github.com/agenticgokit/agenticgokit/core"
	// Registers the "vllm" provider factory with core's registry (init()).
	_ "github.com/agenticgokit/agenticgokit/plugins/llm/vllm"
)

// Settings configure the vLLM provider.
type Settings struct {
	BaseURL     string
	Model       string
	APIKey      string
	MaxTokens   int
	Temperature float64
	TopP        float64
	TopK        int
	HTTPTimeout time.Duration
}

// New constructs a core.ModelProvider backed by the vLLM plugin.
// vLLM is OpenAI-compatible; the plugin posts to <BaseURL>/v1/chat/completions.
func New(s Settings) (core.ModelProvider, error) {
	return core.NewModelProviderFromConfig(core.LLMProviderConfig{
		Type:        "vllm",
		BaseURL:     s.BaseURL,
		Model:       s.Model,
		APIKey:      s.APIKey,
		MaxTokens:   s.MaxTokens,
		Temperature: s.Temperature,
		VLLMTopP:    s.TopP,
		VLLMTopK:    s.TopK,
		HTTPTimeout: s.HTTPTimeout,
	})
}

// Health performs GET <BaseURL>/health (the vLLM liveness endpoint).
func Health(ctx context.Context, baseURL, apiKey string) error {
	return ping(ctx, strings.TrimSuffix(baseURL, "/")+"/health", apiKey, nil)
}

// ListModels performs GET <BaseURL>/v1/models and returns the model IDs.
func ListModels(ctx context.Context, baseURL, apiKey string) ([]string, error) {
	var parsed struct {
		Data []struct {
			ID string `json:"id"`
		} `json:"data"`
	}
	url := strings.TrimSuffix(baseURL, "/") + "/v1/models"
	if err := ping(ctx, url, apiKey, &parsed); err != nil {
		return nil, err
	}
	ids := make([]string, len(parsed.Data))
	for i, m := range parsed.Data {
		ids[i] = m.ID
	}
	return ids, nil
}

// ping does a GET and optionally decodes the JSON body into out.
func ping(ctx context.Context, url, apiKey string, out any) error {
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, url, nil)
	if err != nil {
		return err
	}
	if apiKey != "" {
		req.Header.Set("Authorization", "Bearer "+apiKey)
	}
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		return fmt.Errorf("request to %s failed: %w", url, err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		body, _ := io.ReadAll(io.LimitReader(resp.Body, 512))
		return fmt.Errorf("%s returned status %d: %s", url, resp.StatusCode, strings.TrimSpace(string(body)))
	}
	if out != nil {
		return json.NewDecoder(resp.Body).Decode(out)
	}
	return nil
}
