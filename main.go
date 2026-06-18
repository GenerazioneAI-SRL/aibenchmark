// Command aibenchmark benchmarks a vLLM server by simulating concurrent
// 2-agent conversations using AgenticGoKit's vLLM provider.
//
// Connection settings (URL, model, key) are read from a .env file; load shape
// (conversations, concurrency, turns, ...) is controlled by CLI flags.
package main

import (
	"context"
	"fmt"
	"os"
	"os/signal"
	"syscall"
	"time"

	"aibenchmark/internal/bench"
	"aibenchmark/internal/config"
	"aibenchmark/internal/provider"
	"aibenchmark/internal/report"
	"aibenchmark/internal/scenario"
)

func main() {
	if err := run(); err != nil {
		fmt.Fprintln(os.Stderr, "error:", err)
		os.Exit(1)
	}
}

func run() error {
	cfg, err := config.Load()
	if err != nil {
		return err
	}

	// Documentation-only mode: needs no server or config.
	if cfg.Explain {
		report.Explain(os.Stdout)
		return nil
	}

	if err := cfg.Validate(); err != nil {
		return err
	}

	// Cancel on Ctrl-C / SIGTERM: in-flight requests abort, a partial report prints.
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stop()

	// Preflight-only modes.
	if cfg.Health {
		hctx, cancel := context.WithTimeout(ctx, 10*time.Second)
		defer cancel()
		if err := provider.Health(hctx, cfg.BaseURL, cfg.APIKey); err != nil {
			return fmt.Errorf("health check failed: %w", err)
		}
		fmt.Println("vLLM healthy:", cfg.BaseURL)
		return nil
	}
	if cfg.ListModels {
		lctx, cancel := context.WithTimeout(ctx, 10*time.Second)
		defer cancel()
		models, err := provider.ListModels(lctx, cfg.BaseURL, cfg.APIKey)
		if err != nil {
			return err
		}
		fmt.Println("Models on", cfg.BaseURL+":")
		for _, m := range models {
			fmt.Println("  -", m)
		}
		return nil
	}

	scenarios, err := scenario.Select(cfg.Scenario)
	if err != nil {
		return err
	}
	scenarios = bench.Shuffle(scenarios, cfg.Seed)

	prov, err := provider.New(provider.Settings{
		BaseURL:     cfg.BaseURL,
		Model:       cfg.Model,
		APIKey:      cfg.APIKey,
		MaxTokens:   cfg.MaxTokens,
		Temperature: cfg.Temperature,
		TopP:        cfg.TopP,
		TopK:        cfg.TopK,
		HTTPTimeout: cfg.Timeout,
	})
	if err != nil {
		return fmt.Errorf("failed to build vLLM provider: %w", err)
	}

	fmt.Fprintf(os.Stderr, "Benchmarking %s (model %q): %d conversations × %d turns, concurrency %d\n",
		cfg.BaseURL, cfg.Model, cfg.Conversations, cfg.Turns, cfg.Concurrency)

	samples, wall := bench.Run(ctx, cfg, prov, scenarios)
	if len(samples) == 0 {
		return fmt.Errorf("no samples collected (cancelled before any call completed?)")
	}

	agg := bench.Summarize(samples, wall, cfg.Conversations, cfg.Concurrency, cfg.Turns, cfg.Stream)
	report.Text(os.Stdout, agg)
	fmt.Fprintln(os.Stderr, "(run with -explain for what each statistic means)")

	if cfg.JSONOut != "" {
		if err := report.JSON(cfg.JSONOut, agg); err != nil {
			return fmt.Errorf("writing JSON report: %w", err)
		}
		fmt.Fprintln(os.Stderr, "wrote JSON report:", cfg.JSONOut)
	}
	if cfg.CSVOut != "" {
		if err := report.CSV(cfg.CSVOut, samples); err != nil {
			return fmt.Errorf("writing CSV samples: %w", err)
		}
		fmt.Fprintln(os.Stderr, "wrote CSV samples:", cfg.CSVOut)
	}

	if ctx.Err() != nil {
		fmt.Fprintln(os.Stderr, "note: run was interrupted; report is partial")
	}
	return nil
}
