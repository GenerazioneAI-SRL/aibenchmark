// Package agent models a single conversational agent backed by a shared
// AgenticGoKit model provider, and measures each reply it produces.
package agent

import (
	"context"
	"fmt"
	"strings"
	"time"

	"github.com/agenticgokit/agenticgokit/core"
)

// Line is one utterance in a transcript.
type Line struct {
	Speaker string
	Text    string
}

// Agent is one side of a dialogue. It is stateless and safe to share across
// goroutines: conversation state lives in the transcript passed to Speak.
type Agent struct {
	Name   string
	System string

	prov        core.ModelProvider
	maxTokens   int
	temperature float32
	stream      bool
	timeout     time.Duration
}

// Options configure agent behaviour (shared by both agents in a conversation).
type Options struct {
	MaxTokens   int
	Temperature float64
	Stream      bool
	Timeout     time.Duration
}

// New builds an agent over a shared provider.
func New(name, system string, prov core.ModelProvider, opt Options) *Agent {
	return &Agent{
		Name:        name,
		System:      system,
		prov:        prov,
		maxTokens:   opt.MaxTokens,
		temperature: float32(opt.Temperature),
		stream:      opt.Stream,
		timeout:     opt.Timeout,
	}
}

// Reply is the measured outcome of a single Speak call.
type Reply struct {
	Text             string
	PromptTokens     int
	CompletionTokens int // approximate (chunk count) in stream mode
	TotalTokens      int
	Latency          time.Duration // wall time of the whole call
	TTFT             time.Duration // time to first token (stream mode only)
	FinishReason     string
	Approx           bool // true when token counts are approximate (stream mode)
	Err              error
}

// Speak produces the agent's next message given the conversation so far.
func (a *Agent) Speak(ctx context.Context, transcript []Line) Reply {
	ctx, cancel := context.WithTimeout(ctx, a.timeout)
	defer cancel()

	prompt := core.Prompt{
		System: a.System,
		User:   a.renderUser(transcript),
		Parameters: core.ModelParameters{
			Temperature: core.FloatPtr(a.temperature),
			MaxTokens:   core.Int32Ptr(int32(a.maxTokens)),
		},
	}

	if a.stream {
		return a.speakStream(ctx, prompt)
	}
	return a.speakCall(ctx, prompt)
}

func (a *Agent) speakCall(ctx context.Context, prompt core.Prompt) Reply {
	start := time.Now()
	resp, err := a.prov.Call(ctx, prompt)
	lat := time.Since(start)
	if err != nil {
		return Reply{Latency: lat, Err: err}
	}
	return Reply{
		Text:             strings.TrimSpace(resp.Content),
		PromptTokens:     resp.Usage.PromptTokens,
		CompletionTokens: resp.Usage.CompletionTokens,
		TotalTokens:      resp.Usage.TotalTokens,
		Latency:          lat,
		FinishReason:     resp.FinishReason,
	}
}

func (a *Agent) speakStream(ctx context.Context, prompt core.Prompt) Reply {
	start := time.Now()
	ch, err := a.prov.Stream(ctx, prompt)
	if err != nil {
		return Reply{Latency: time.Since(start), Err: err}
	}

	var b strings.Builder
	var ttft time.Duration
	chunks := 0
	for tok := range ch {
		if tok.Error != nil {
			return Reply{Text: b.String(), Latency: time.Since(start), TTFT: ttft, Err: tok.Error}
		}
		if tok.Content == "" {
			continue
		}
		if chunks == 0 {
			ttft = time.Since(start)
		}
		chunks++
		b.WriteString(tok.Content)
	}
	lat := time.Since(start)
	// Streaming responses carry no usage block: approximate completion tokens
	// by the number of streamed chunks (vLLM streams ~1 token per chunk).
	return Reply{
		Text:             strings.TrimSpace(b.String()),
		CompletionTokens: chunks,
		TotalTokens:      chunks,
		Latency:          lat,
		TTFT:             ttft,
		Approx:           true,
	}
}

// renderUser folds the running transcript into a single user message and
// instructs the model to continue as this agent.
func (a *Agent) renderUser(transcript []Line) string {
	var b strings.Builder
	b.WriteString("This is a dialogue. Conversation so far:\n\n")
	for _, l := range transcript {
		fmt.Fprintf(&b, "%s: %s\n", l.Speaker, l.Text)
	}
	fmt.Fprintf(&b, "\nReply as %s with a single, concise message (1-3 sentences). Do not write your name or any prefix.", a.Name)
	return b.String()
}
