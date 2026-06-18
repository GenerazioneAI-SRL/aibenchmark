package bench

import (
	"sort"
	"time"
)

// Sample is the measured result of one LLM call (one agent reply).
type Sample struct {
	Conversation int           `json:"conversation"`
	Turn         int           `json:"turn"`
	Scenario     string        `json:"scenario"`
	Agent        string        `json:"agent"`
	Latency      time.Duration `json:"latency_ns"`
	TTFT         time.Duration `json:"ttft_ns"`
	PromptTokens int           `json:"prompt_tokens"`
	CompTokens   int           `json:"completion_tokens"`
	TotalTokens  int           `json:"total_tokens"`
	OK           bool          `json:"ok"`
	Err          string        `json:"error,omitempty"`
}

// Stats summarises a set of durations.
type Stats struct {
	Count int           `json:"count"`
	Min   time.Duration `json:"min_ns"`
	Mean  time.Duration `json:"mean_ns"`
	P50   time.Duration `json:"p50_ns"`
	P90   time.Duration `json:"p90_ns"`
	P95   time.Duration `json:"p95_ns"`
	P99   time.Duration `json:"p99_ns"`
	Max   time.Duration `json:"max_ns"`
}

// ScenarioAgg holds per-scenario rollups.
type ScenarioAgg struct {
	OK         int   `json:"ok"`
	Failed     int   `json:"failed"`
	CompTokens int   `json:"completion_tokens"`
	Latency    Stats `json:"latency"`
}

// Aggregate is the full benchmark result, ready to print or serialise.
type Aggregate struct {
	Conversations int           `json:"conversations"`
	Concurrency   int           `json:"concurrency"`
	Turns         int           `json:"turns_per_conversation"`
	Streamed      bool          `json:"streamed"`
	ApproxTokens  bool          `json:"approx_tokens"`
	Wall          time.Duration `json:"wall_ns"`

	Calls  int `json:"calls"`
	OK     int `json:"ok"`
	Failed int `json:"failed"`

	PromptTokens int `json:"prompt_tokens"`
	CompTokens   int `json:"completion_tokens"`
	TotalTokens  int `json:"total_tokens"`

	ReqPerSec        float64 `json:"requests_per_sec"`
	OutTokPerSec     float64 `json:"output_tokens_per_sec"`     // system throughput
	TotTokPerSec     float64 `json:"total_tokens_per_sec"`      // prompt+completion / wall
	MeanTokPerReqSec float64 `json:"mean_tokens_per_sec_per_req"` // per-request decode rate

	Latency Stats `json:"latency"`
	TTFT    Stats `json:"ttft"`

	PerScenario map[string]*ScenarioAgg `json:"per_scenario"`
	Errors      map[string]int          `json:"errors,omitempty"`
}

// Summarize turns raw samples + wall clock into an Aggregate.
func Summarize(samples []Sample, wall time.Duration, conversations, concurrency, turns int, streamed bool) Aggregate {
	agg := Aggregate{
		Conversations: conversations,
		Concurrency:   concurrency,
		Turns:         turns,
		Streamed:      streamed,
		Wall:          wall,
		Calls:         len(samples),
		PerScenario:   map[string]*ScenarioAgg{},
		Errors:        map[string]int{},
	}

	var okLatencies, ttfts []time.Duration
	perScenLat := map[string][]time.Duration{}
	var sumPerReqDecode float64
	var perReqDecodeN int

	for _, s := range samples {
		sa := agg.PerScenario[s.Scenario]
		if sa == nil {
			sa = &ScenarioAgg{}
			agg.PerScenario[s.Scenario] = sa
		}
		if !s.OK {
			agg.Failed++
			sa.Failed++
			if s.Err != "" {
				agg.Errors[s.Err]++
			}
			continue
		}
		agg.OK++
		sa.OK++
		agg.PromptTokens += s.PromptTokens
		agg.CompTokens += s.CompTokens
		agg.TotalTokens += s.TotalTokens
		sa.CompTokens += s.CompTokens

		okLatencies = append(okLatencies, s.Latency)
		perScenLat[s.Scenario] = append(perScenLat[s.Scenario], s.Latency)
		if s.TTFT > 0 {
			ttfts = append(ttfts, s.TTFT)
		}
		// Per-request decode rate: completion tokens over decode time.
		// In stream mode use latency-after-first-token; otherwise full latency.
		decode := s.Latency
		if s.TTFT > 0 && s.Latency > s.TTFT {
			decode = s.Latency - s.TTFT
		}
		if s.CompTokens > 0 && decode > 0 {
			sumPerReqDecode += float64(s.CompTokens) / decode.Seconds()
			perReqDecodeN++
		}
		if s.PromptTokens == 0 && s.CompTokens > 0 {
			agg.ApproxTokens = true // stream mode (no usage block)
		}
	}

	agg.Latency = computeStats(okLatencies)
	agg.TTFT = computeStats(ttfts)

	secs := wall.Seconds()
	if secs > 0 {
		agg.ReqPerSec = float64(agg.OK) / secs
		agg.OutTokPerSec = float64(agg.CompTokens) / secs
		agg.TotTokPerSec = float64(agg.TotalTokens) / secs
	}
	if perReqDecodeN > 0 {
		agg.MeanTokPerReqSec = sumPerReqDecode / float64(perReqDecodeN)
	}
	for name, lats := range perScenLat {
		agg.PerScenario[name].Latency = computeStats(lats)
	}
	if len(agg.Errors) == 0 {
		agg.Errors = nil
	}
	return agg
}

// computeStats returns min/mean/percentiles/max over the durations.
func computeStats(d []time.Duration) Stats {
	if len(d) == 0 {
		return Stats{}
	}
	sorted := make([]time.Duration, len(d))
	copy(sorted, d)
	sort.Slice(sorted, func(i, j int) bool { return sorted[i] < sorted[j] })

	var sum time.Duration
	for _, v := range sorted {
		sum += v
	}
	return Stats{
		Count: len(sorted),
		Min:   sorted[0],
		Mean:  sum / time.Duration(len(sorted)),
		P50:   percentile(sorted, 0.50),
		P90:   percentile(sorted, 0.90),
		P95:   percentile(sorted, 0.95),
		P99:   percentile(sorted, 0.99),
		Max:   sorted[len(sorted)-1],
	}
}

// percentile returns the p-quantile of an already-sorted slice (nearest-rank).
func percentile(sorted []time.Duration, p float64) time.Duration {
	if len(sorted) == 0 {
		return 0
	}
	rank := int(float64(len(sorted))*p + 0.5)
	if rank < 1 {
		rank = 1
	}
	if rank > len(sorted) {
		rank = len(sorted)
	}
	return sorted[rank-1]
}
