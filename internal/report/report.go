// Package report renders benchmark aggregates as human-readable text, JSON, or CSV.
package report

import (
	"encoding/csv"
	"encoding/json"
	"fmt"
	"io"
	"os"
	"sort"
	"strconv"
	"time"

	"aibenchmark/internal/bench"
)

// Text writes a formatted summary of the aggregate to w.
func Text(w io.Writer, a bench.Aggregate) {
	fmt.Fprintln(w, "============================================================")
	fmt.Fprintln(w, "  vLLM benchmark — 2-agent conversations (AgenticGoKit)")
	fmt.Fprintln(w, "============================================================")
	fmt.Fprintf(w, "Conversations   : %d (concurrency %d, %d turns each)\n", a.Conversations, a.Concurrency, a.Turns)
	fmt.Fprintf(w, "LLM calls       : %d  (ok %d, failed %d)\n", a.Calls, a.OK, a.Failed)
	fmt.Fprintf(w, "Wall time       : %s\n", round(a.Wall))
	mode := "complete (Call)"
	if a.Streamed {
		mode = "streaming (Stream)"
	}
	fmt.Fprintf(w, "Mode            : %s\n", mode)
	fmt.Fprintln(w)

	fmt.Fprintln(w, "-- Throughput --------------------------------------------")
	fmt.Fprintf(w, "Requests/sec        : %.2f\n", a.ReqPerSec)
	fmt.Fprintf(w, "Output tokens/sec   : %.1f  (system)\n", a.OutTokPerSec)
	fmt.Fprintf(w, "Total  tokens/sec   : %.1f\n", a.TotTokPerSec)
	fmt.Fprintf(w, "Per-request decode  : %.1f tok/sec (mean)\n", a.MeanTokPerReqSec)
	fmt.Fprintln(w)

	fmt.Fprintln(w, "-- Tokens ------------------------------------------------")
	tnote := ""
	if a.ApproxTokens {
		tnote = "  (approx: stream mode counts chunks)"
	}
	fmt.Fprintf(w, "Prompt tokens       : %d\n", a.PromptTokens)
	fmt.Fprintf(w, "Completion tokens   : %d%s\n", a.CompTokens, tnote)
	fmt.Fprintf(w, "Total tokens        : %d\n", a.TotalTokens)
	fmt.Fprintln(w)

	fmt.Fprintln(w, "-- Latency (per call) ------------------------------------")
	printStats(w, a.Latency)
	if a.TTFT.Count > 0 {
		fmt.Fprintln(w)
		fmt.Fprintln(w, "-- Time to first token -----------------------------------")
		printStats(w, a.TTFT)
	}

	if len(a.PerScenario) > 0 {
		fmt.Fprintln(w)
		fmt.Fprintln(w, "-- Per scenario ------------------------------------------")
		fmt.Fprintf(w, "%-14s %5s %7s %10s %10s %10s\n", "scenario", "ok", "failed", "p50", "p90", "p99")
		names := make([]string, 0, len(a.PerScenario))
		for n := range a.PerScenario {
			names = append(names, n)
		}
		sort.Strings(names)
		for _, n := range names {
			s := a.PerScenario[n]
			fmt.Fprintf(w, "%-14s %5d %7d %10s %10s %10s\n",
				n, s.OK, s.Failed, round(s.Latency.P50), round(s.Latency.P90), round(s.Latency.P99))
		}
	}

	if len(a.Errors) > 0 {
		fmt.Fprintln(w)
		fmt.Fprintln(w, "-- Errors ------------------------------------------------")
		type kv struct {
			msg string
			n   int
		}
		var es []kv
		for m, n := range a.Errors {
			es = append(es, kv{m, n})
		}
		sort.Slice(es, func(i, j int) bool { return es[i].n > es[j].n })
		for _, e := range es {
			fmt.Fprintf(w, "%4dx  %s\n", e.n, e.msg)
		}
	}
	fmt.Fprintln(w, "============================================================")
}

// Explain prints the meaning of every statistic the benchmark reports.
func Explain(w io.Writer) {
	fmt.Fprint(w, `============================================================
  What each statistic means
============================================================
Each conversation runs 2 agents that alternate turns; every turn is
one LLM call (one "request"). Many conversations run concurrently
(goroutines). Stats below are over all calls in the timed window
(warmup calls excluded).

-- Run header --------------------------------------------
Conversations : how many 2-agent dialogues ran, the -concurrency in
                flight at once, and -turns (LLM calls) per dialogue.
LLM calls     : total agent replies = ok (succeeded) + failed.
Wall time     : real elapsed time of the measured run (excludes warmup).
                All "/sec" figures below divide by this.
Mode          : "complete" = one Call per reply (exact token usage);
                "streaming" = tokens streamed (lets us measure TTFT, but
                token counts become approximate — see Tokens).

-- Throughput --------------------------------------------
Requests/sec      : successful LLM calls / wall time. Request-level
                    throughput of the whole system at this concurrency.
Output tokens/sec : generated (completion) tokens / wall time. THE headline
   (system)         serving-capacity number — total tokens the server
                    produces per second across all concurrent requests.
                    Grows as you raise -concurrency until the GPU saturates.
Total tokens/sec  : (prompt + completion) tokens / wall time. Includes
                    input the server had to read (prefill), not just output.
Per-request decode: mean generation speed of a SINGLE request
                    (completion tokens / decode time; decode time excludes
                    the time-to-first-token in stream mode). This is the
                    speed one user feels and does NOT grow with concurrency —
                    under load it usually drops as requests share the GPU.

-- Tokens ------------------------------------------------
Prompt tokens     : input tokens sent (summed). The transcript is resent each
                    turn, so it grows through a conversation. 0 in stream mode
                    (the streaming API returns no usage block).
Completion tokens : tokens generated (summed). In stream mode this is
                    APPROXIMATE — counted as the number of streamed chunks.
Total tokens      : prompt + completion.

-- Latency (per call) ------------------------------------
Wall time of one agent reply: request sent -> full response received.
  min / mean / max : fastest, average, slowest call.
  p50  : median — half the calls were faster than this.
  p90  : 90% of calls were faster (10% slower). Typical "felt" worst case.
  p95  : 95% were faster.
  p99  : tail latency — only 1% were slower. Catches stalls/queueing.
Percentiles matter more than the mean: a few slow calls under load show up
in p95/p99 long before they move the average.

-- Time to first token (stream mode only) ----------------
Delay from sending the request to the first token arriving. Measures
responsiveness (how fast output STARTS), separate from total latency.
Large TTFT = queueing or slow prefill; key for chat UX.

-- Per scenario ------------------------------------------
The same ok/failed counts and latency percentiles, split by dialogue type
(debate, interview, ...). Reveals whether some prompt styles run slower.

-- Errors ------------------------------------------------
Failed calls grouped by error message, with a count each. A conversation
stops at its first error (remaining turns are not attempted).
============================================================
`)
}

func printStats(w io.Writer, s bench.Stats) {
	if s.Count == 0 {
		fmt.Fprintln(w, "(no successful calls)")
		return
	}
	fmt.Fprintf(w, "min %s  mean %s  p50 %s  p90 %s  p95 %s  p99 %s  max %s\n",
		round(s.Min), round(s.Mean), round(s.P50), round(s.P90), round(s.P95), round(s.P99), round(s.Max))
}

// JSON writes the aggregate as indented JSON to the given path.
func JSON(path string, a bench.Aggregate) (err error) {
	f, err := os.Create(path)
	if err != nil {
		return err
	}
	defer func() {
		if cerr := f.Close(); cerr != nil && err == nil {
			err = cerr
		}
	}()
	enc := json.NewEncoder(f)
	enc.SetIndent("", "  ")
	return enc.Encode(a)
}

// CSV writes raw per-call samples to the given path.
func CSV(path string, samples []bench.Sample) (err error) {
	f, err := os.Create(path)
	if err != nil {
		return err
	}
	defer func() {
		if cerr := f.Close(); cerr != nil && err == nil {
			err = cerr
		}
	}()
	cw := csv.NewWriter(f)

	header := []string{"conversation", "turn", "scenario", "agent", "ok",
		"latency_ms", "ttft_ms", "prompt_tokens", "completion_tokens", "total_tokens", "error"}
	if err := cw.Write(header); err != nil {
		return err
	}
	for _, s := range samples {
		rec := []string{
			strconv.Itoa(s.Conversation),
			strconv.Itoa(s.Turn),
			s.Scenario,
			s.Agent,
			strconv.FormatBool(s.OK),
			ms(s.Latency),
			ms(s.TTFT),
			strconv.Itoa(s.PromptTokens),
			strconv.Itoa(s.CompTokens),
			strconv.Itoa(s.TotalTokens),
			s.Err,
		}
		if err := cw.Write(rec); err != nil {
			return err
		}
	}
	cw.Flush()
	return cw.Error()
}

func ms(d time.Duration) string {
	return strconv.FormatFloat(float64(d)/float64(time.Millisecond), 'f', 2, 64)
}

// round trims sub-millisecond noise for display.
func round(d time.Duration) time.Duration {
	if d == 0 {
		return 0
	}
	if d < time.Millisecond {
		return d.Round(time.Microsecond)
	}
	return d.Round(time.Millisecond)
}
