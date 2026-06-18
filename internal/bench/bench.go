// Package bench orchestrates concurrent 2-agent conversations against a vLLM
// server and aggregates per-call latency / throughput metrics.
package bench

import (
	"context"
	"fmt"
	"math/rand"
	"os"
	"sync"
	"sync/atomic"
	"time"

	"github.com/agenticgokit/agenticgokit/core"

	"aibenchmark/internal/agent"
	"aibenchmark/internal/config"
	"aibenchmark/internal/scenario"
)

// Run executes cfg.Conversations 2-agent conversations, at most cfg.Concurrency
// at a time (one goroutine per conversation), and returns the raw samples plus
// the timed wall-clock window.
func Run(ctx context.Context, cfg *config.Config, prov core.ModelProvider, scenarios []scenario.Scenario) ([]Sample, time.Duration) {
	opt := agent.Options{
		MaxTokens:   cfg.MaxTokens,
		Temperature: cfg.Temperature,
		Stream:      cfg.Stream,
		Timeout:     cfg.Timeout,
	}

	// Warmup (not timed, not recorded): exercise the server / JIT before measuring.
	if cfg.Warmup > 0 {
		warmup(ctx, cfg, prov, scenarios[0], opt)
	}

	// Disjoint result slots → no shared mutation, no locks on the hot path.
	results := make([][]Sample, cfg.Conversations)
	sem := make(chan struct{}, cfg.Concurrency)
	var wg sync.WaitGroup
	var done int64

	start := time.Now()
loop:
	for i := 0; i < cfg.Conversations; i++ {
		select {
		case <-ctx.Done():
			break loop // stop launching; finish in-flight work
		case sem <- struct{}{}:
		}
		wg.Add(1)
		go func(id int) {
			defer wg.Done()
			defer func() { <-sem }()

			sc := scenarios[id%len(scenarios)]
			results[id] = runConversation(ctx, id, sc, prov, cfg, opt)

			n := atomic.AddInt64(&done, 1)
			if cfg.Progress {
				fmt.Fprintf(os.Stderr, "\r[%d/%d] conversations done", n, cfg.Conversations)
			}
		}(i)
	}
	wg.Wait()
	wall := time.Since(start)
	if cfg.Progress {
		fmt.Fprintln(os.Stderr)
	}

	var samples []Sample
	for _, r := range results {
		samples = append(samples, r...)
	}
	return samples, wall
}

// runConversation drives one full back-and-forth dialogue and returns one
// Sample per agent reply.
func runConversation(ctx context.Context, id int, sc scenario.Scenario, prov core.ModelProvider, cfg *config.Config, opt agent.Options) []Sample {
	a := agent.New(sc.A.Name, sc.A.System, prov, opt)
	b := agent.New(sc.B.Name, sc.B.System, prov, opt)
	agents := [2]*agent.Agent{a, b}

	// Seed with the scenario opener; agent A replies first.
	transcript := []agent.Line{{Speaker: "Topic", Text: sc.Opener}}
	out := make([]Sample, 0, cfg.Turns)

	for turn := 0; turn < cfg.Turns; turn++ {
		if ctx.Err() != nil {
			break
		}
		speaker := agents[turn%2]
		reply := speaker.Speak(ctx, transcript)

		s := Sample{
			Conversation: id,
			Turn:         turn,
			Scenario:     sc.Name,
			Agent:        speaker.Name,
			Latency:      reply.Latency,
			TTFT:         reply.TTFT,
			PromptTokens: reply.PromptTokens,
			CompTokens:   reply.CompletionTokens,
			TotalTokens:  reply.TotalTokens,
			OK:           reply.Err == nil,
		}
		if reply.Err != nil {
			s.Err = reply.Err.Error()
			out = append(out, s)
			break // abort this conversation on first error
		}
		out = append(out, s)
		transcript = append(transcript, agent.Line{Speaker: speaker.Name, Text: reply.Text})
	}
	return out
}

// warmup issues a few discarded calls so cold-start latency does not skew stats.
func warmup(ctx context.Context, cfg *config.Config, prov core.ModelProvider, sc scenario.Scenario, opt agent.Options) {
	if cfg.Progress {
		fmt.Fprintf(os.Stderr, "warming up (%d calls)...\n", cfg.Warmup)
	}
	a := agent.New(sc.A.Name, sc.A.System, prov, opt)
	for i := 0; i < cfg.Warmup; i++ {
		if ctx.Err() != nil {
			return
		}
		a.Speak(ctx, []agent.Line{{Speaker: "Topic", Text: sc.Opener}})
	}
}

// Shuffle reorders scenarios deterministically for the given seed, so the
// conversation→scenario mapping varies run to run when desired.
func Shuffle(scenarios []scenario.Scenario, seed int64) []scenario.Scenario {
	out := make([]scenario.Scenario, len(scenarios))
	copy(out, scenarios)
	r := rand.New(rand.NewSource(seed))
	r.Shuffle(len(out), func(i, j int) { out[i], out[j] = out[j], out[i] })
	return out
}
